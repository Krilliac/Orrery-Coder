# Round07 independent repair evaluation

This is an original, small behavioral benchmark, not a standard public leaderboard. Forty distinct named families are split into twelve development repairs plus four working controls, and twenty fresh final repairs plus four working controls. All families were reserved with the data lane before training corpus admission. Round06 families are excluded. Hidden assertions and reference implementations remain local to this evaluation lane and never enter model inputs, training, or proposal selection.

Each prompt is a round06-compatible prepared-public row with explicit `id`, `split`, `family`, `path`, `source`, `tests`, and `messages`. The messages include actual read and public-test tool receipts. Candidate input is JSONL: `{"id":"...","candidates":[{"text":"literal tool action","tokens":123}, ...]}`. One greedy and up to three sampled proposals are supported. Model selection requires all four proposals for all sixteen dev tasks, to preserve comparable budgets. Decoding is frozen in `protocol.json`: seed `707191+13*index`, sampling seed plus one, T=0.8, top_p=0.95, max160 new tokens. Greedy is deterministic. Preserve task order and exact prompts across checkpoints.

Use the corrected canonical-LF seal: protocol SHA256 `a66b446dc160c8d3b1e9319233cf1b2a7a0e432846c9e606d13c6e33dea8a90e`; dev prepared-public SHA256 `28bfe29fd9aec07632e15b404fd6c1c61356ba65880253ff7262c50949890985`. A synthetic destructive-edit test detected CRLF in the original read receipts. V2 changes only those receipt newlines; public/private fixtures, assertions and selection rules are byte-identical. The original seal remains under `pre-canonical-newlines/`. Main/Node observed a provisional old-start1/12 result; it is discarded and must not enter selection. `AUDIT.json` verifies all forty actual Windows tool reads, literal edits and edited-reference WASI behaviors, with zero hidden-assertion leakage. Every retained model must use corrected prompts.

All candidate programs execute only in the existing genuine CPython3.12 WASI judge: no host candidate execution, network or process access, read-only interpreter standard library,192MiB guest memory,3B fuel,1.5s guest deadline, bounded output and hard parent-worker supervision. Fixtures use bounded ordinary Python. The grader reports functional correctness under these constraints; unsupported or resource-limited candidates fail rather than gaining host capabilities.

From the workspace, score one dev model:

```powershell
python training-round07/eval/score.py select --input CANDIDATES.jsonl --label start --out training-round07/eval/scores-start
python training-round07/eval/score.py grade --out training-round07/eval/scores-start
```

`select` never opens hidden assertions. It saves durable public-only choices and hashes before `grade` opens external behavioral assertions. Methods are `native_first` (functional pass@1), `public_selected_K` (first valid visible-passing proposal, otherwise the first proposal), and a separately labeled safe-original guard for already-working files. Public-selected K is not an oracle pass@4. Reports include exact task/family denominators, per-family macro success, visible false accepts, effective tool validity, noops, and raw first-proposal working-file damage. The guard never masks those raw diagnostics. `metrics.json` contains aggregates for model selection; `summary.json` additionally contains private per-task grading evidence and must stay outside training/generation lanes.

The preregistered dev labels, in tiebreak order, are `start`, `minute-030`, `minute-060`, `minute-090`, `minute-120`, `minute-150`, `last`. All seven complete dev scores are required. A candidate is eligible only when raw first-proposal working-file damage does not exceed the starting adapter. Rank eligible candidates by actual hidden+visible repair passes after public K selection, then native-first repair passes, then earlier checkpoint. The starting adapter is the incumbent on an exact tie. No final results can alter this rule.

Freeze model selection with seven `--score LABEL=DIRECTORY` arguments:

```powershell
python training-round07/eval/score.py choose --score start=START_SCORE_DIR --score minute-030=M030_DIR --score minute-060=M060_DIR --score minute-090=M090_DIR --score minute-120=M120_DIR --score minute-150=M150_DIR --score last=LAST_DIR --out training-round07/eval/model-selection.json
python training-round07/eval/score.py export-final --lock training-round07/eval/model-selection.json --out training-round07/eval/final-prompts-export.json
```

Generate final candidates for the original starting adapter and selected checkpoint on the **same GPU with identical decoding settings**. Preserve hardware/decoding receipts alongside outputs; the CPU grader cannot independently infer physical hardware from generated text. If selected==start, generate once and pass the same JSONL file for both arguments; the comparison is tied by construction. Do not use any final output to select a checkpoint or retrain.

```powershell
python training-round07/eval/score.py confirm --lock training-round07/eval/model-selection.json --starting FINAL_START.jsonl --selected FINAL_SELECTED.jsonl --out training-round07/eval/confirmation
```

`confirm` consumes an exclusive once-only marker, freezes both sides' public choices before opening hidden assertions, and reports the fixed pair. A second confirmation or post-confirmation export is refused. On infrastructure failure, preserve artifacts and involve the integration owner; do not change candidates or silently reset the marker. The selftest exercises synthetic reference actions in a separate cloned benchmark and never consumes the actual final marker. Its scores are plumbing proof only, not model performance.

Before any final confirmation, the training sampling audit established that one edit from near-neighbor `get_tree_depth` was consumed before retirement. The replacement pool excludes that family, but final `nested_list_depth` shares the recursive maximum-depth recipe and is potentially contaminated. `sensitivity-plan.json` predeclares a supplemental nineteen-repair analysis excluding that family, alongside the unchanged frozen twenty-repair primary and unchanged four controls. The full twenty must not be described as entirely contamination-free. No fixtures, assertions, selection rule, or model selection change for this supplement. After the single confirmation:

```powershell
python training-round07/eval/sensitivity.py --confirmation training-round07/eval/confirmation --out training-round07/eval/confirmation/sensitivity.json
```

This command reads scored outcomes, never fixture assertions, and reports paired improvements/harms and exact denominators for both analyses. It never selects or evaluates a new model.
