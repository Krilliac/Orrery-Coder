# Round 06 independent repair evaluation

Thirty cases are sealed in `public.json`, `private.json`, `prepared-public.json` and `protocol.json`: twenty-four distinct repair families plus six working-file controls. Every repair starts with a function that fails its actual public assertion. Every corrected reference passes the public and hidden assertions. Working controls pass both at the start. `verification.json` records all thirty proofs and message digests.

The repair families avoid the training/development recipe families supplied by the data lane. No naming variants inflate the repair count. General algorithms may still occur in historical training. The full family list appears in public metadata. Private references and hidden assertions stay outside model messages and Node1 generation inputs.

Prepared messages contain the real workspace read response and the real public-test receipt. Controls contain passing receipts. The model's next response is one JSON tool action following the existing Orrery tool protocol. All candidate execution occurs in verified CPython/WASI.

## Generation

Use `prepared-public.json` with the same tokenizer/prompt formatting on each worker. Candidate JSONL matches `compute-lab05/search/run.py`.

```json
{"id":"r6-01","family":"gregorian_leap","prompt_token_sha256":"...","candidates":[{"text":"one JSON action","tokens":40,"mean_log_likelihood":-0.2},"three more proposal objects"]}
```

The list order is greedy followed by three stochastic proposals, temperature 0.8, top-p 0.95, maximum 160 new tokens. Root controls main sampling seeds, and bench_controls owns the independently seeded Node1 stream. Within-model parent/tuned comparisons require matching seeds. The selector rejects mismatched prompt-token hashes when supplied.

## Public selection

```powershell
python repair-round06\eval\score.py select --main MAIN.jsonl --node NODE.jsonl --parent PARENT.jsonl --out NEW_OUTPUT_DIR
python repair-round06\eval\score.py grade --out NEW_OUTPUT_DIR
```

`--parent` is optional. A fixed pilot can use `--ids r6-01,r6-05,r6-09,r6-13,r6-17,r6-21,r6-control-01,r6-control-04`. Candidate files must contain all selected IDs with at least four proposals each. The builder fills a missing task-local PROCESSOR_ARCHITECTURE from Python's verified win-amd64 platform identifier for Wasmtime discovery. This affects the task process only.

| Method | Ordered proposal pool |
| --- | --- |
| Main greedy | main0 |
| Node greedy | node0 |
| Main K | main0, main1, main2, main3 |
| Node K | node0, node1, node2, node3 |
| Ensemble K | main0, node0, main1, node1 |
| Hybrid K | main0, node0, discrete0, discrete1 |

Every K method receives four total proposals. The generic discrete generator emits at most two local operator replacements in source order and reads no tests or references. Selection accepts the first actual public-passing proposal, with the method's greedy proposal as fallback. The unchanged source is a common safe option only when its actual public assertions already pass. No family label or hidden result chooses the safe option.

The `select` command reads public fixtures and candidate pools, writes durable `selection.json` decisions, and records exact input/protocol/selector hashes. It never opens `private.json`. Only the later `grade` command loads the private assertions and verifies their sealed hash. Public and hidden checks run independently in fresh guest invocations. The grader records repair passes, separately guarded working-control passes, and raw native greedy valid actions, source changes, noops and damage. It also records parent-to-tuned repair improvements/harms and public false accepts.

Logical proposal budgets are equal across K methods. Generation pools may already contain unused proposals. The report exposes proposed-token totals in the frozen selection. Those totals are counterfactual costs and cannot establish simultaneous device speedup or fresh wall-clock savings.

## Verification

`build_suite.py` refuses to overwrite a sealed protocol. `selftest.py` builds explicitly synthetic proposal pools and exercises full selection plus hidden grading. It proved public-first choices, equal K budgets, unchanged-source safety, complete repair/control denominators, parent-to-tuned transitions, and detection of six deliberate damaging greedy edits to working files. The synthetic scores in `selftest-score/` establish plumbing behavior, not model performance.

Only the private assertion stage can establish generated-model success. A high-confidence claim for coding ability needs the independent measured results and broader repository-edit tests.
