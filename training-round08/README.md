# Orrery repair experiments

The native adapter generates tool actions. The candidate rankers take already proposed source changes and assign an ordering. A CPU judge runs public checks on the resulting programs in CPython WASI. Start with [measured results](RESULTS.md) to see which component helped on which tasks.

## Try the CPU repair selector

From the thread workspace on the main workstation, run the following PowerShell command. Use a new output filename for each invocation.

```powershell
& 'C:/Users/Nathan/Desktop/astra_construct0/.venv-cuda/Scripts/python.exe' -B training-round08/suggest_repair.py `
  --cases training-round08/selector-smoke/example.json `
  --source-root compute-publication05/checkout `
  --wasm-runtime 'D:/CodexScratch/orrery-coder-20261201/eval/wasm/runtime' `
  --wasm-site 'D:/CodexScratch/orrery-coder-20261201/eval/wasm/runtime-env/Lib/site-packages' `
  --out repair-suggestion.json
```

The example contains a two-argument function that subtracts its inputs and two public assertions for addition. The tested command returned a literal edit from subtraction to addition after one candidate check. The input accepts a JSON object or array with `id`, `request`, `path`, `source` and `tests`. Supply the source as text. The program writes its suggested action to the requested JSON output and leaves application of the action to the caller.

The selector first checks the original. If it passes, it returns `already_passes`. Otherwise it proposes up to twelve local Python mutations, ranks them using [the trained lexical weights](lexical/combined/weights.npy), and tries up to four public checks. A passing proposal yields a single literal edit. Exhausting the budget yields `no_public_passing_proposal`. A public pass can still be wrong on other inputs.

## Model and evidence locations

- [Matched RTX training](rtx/matched/) contains the ordinary and edit-weighted adapter snapshots, data seals and validation receipts.
- [Frozen Radeon ranker](ranker/frozen/) contains the neural scoring head, configuration and loader. Its parent is the local dense 538M base with the round-06 adapter. [Ranker instructions](ranker/README.md)
- [Frozen model selection](confirmation/frozen-models.json) binds the selected native weights, both rankers and the common ranker-training data before final evaluation.
- [Source-family comparison](metrics/indomain-rankers.json) measures proposal ranking on all 24 reserved functions. The full denominator includes cases for which the generator never produced a passing repair.
- [Matched anchor follow-up](ANCHOR-FOLLOWUP.md) records the separate source-line experiment and the rule for its new confirmation set.

## Try the line-anchor adapter

For a prepared public task list containing tool messages, use the same generation entry point that produced the test outputs. Supply a new output directory. An example using the already measured public confirmation inputs is shown below.

```powershell
& 'C:/Users/Nathan/Desktop/astra_construct0/.venv-cuda/Scripts/python.exe' -B repair-round06/experiment.py generate `
  --source compute-publication05/checkout `
  --model repair-round06/base-release `
  --adapter training-round08/rtx/anchor-pair/line/trained/ordinary-512/repair-adapter.safetensors `
  --public training-round08/data/anchor-followup/public.json `
  --samples 3 --seed 90291 --out line-anchor-suggestions
```

The output contains one greedy action and three sampled actions per task. The adapter requires the same round-04 parent with weight-file SHA-256 `45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84`. Its learned weight file has SHA-256 `4bf0a6efe9880401d3958306efb839a88c6256c60f65de23f1832dd9d08f9d4a`.
