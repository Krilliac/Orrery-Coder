# Orrery tool-use data and evaluation

Execution-grounded tool-use data for the Orrery runtime format v1 (ChatML, Hermes `<tool_call>`, `<tool_response>` in a
user turn). No LLM writes any of it: task families build a sandbox file system with known ground truth, canonical
bash and PowerShell solutions are executed for real, and a trajectory is kept only if the sandbox-checked answer passes.

| file | role |
|---|---|
| `sandbox.py` | run a script in `bash` (Git Bash `usr/bin/bash.exe` on Windows), `pwsh` or `cmd` in a temp workdir: timeout (process tree killed), output cap, allowlisted env, controllable PATH, `hide=[...]` to make a tool really missing. **Not a security sandbox** (no network or file-system jail). |
| `tasks.py` | 12 families (9 train, 3 held-out: `git_query`, `dup_cleanup`, `config_edit`), canonical solutions in both shells, failure injection, destructive-command detection |
| `protocol.py` | tools `run` / `read_file` / `write_file` / `final`, system prompt, observation JSON, and the `posttrain_code` shim |
| `build_sft.py` | build `train.jsonl`, `validation.jsonl`, `heldout_tasks.jsonl`, `manifest.json` (rows in the `orrery/posttrain_code.py --tool-dialogues` schema; every row is checked with its own validator) |
| `posttrain_tooluse.py` | runs `posttrain_code.py --tool-dialogues` with the new tool names and schemas (the stock loader only knows its six built-in actions) |
| `eval_tooluse.py` | held-out evaluation of any `policy(messages) -> text`: success@1, mean tool calls, destructive-without-ask |

```
python orrery-zero/tooluse/build_sft.py --out DIR --train-seeds 200 --val-seeds 10 --heldout-seeds 20 [--tokenizer TOKDIR]
python orrery-zero/tooluse/posttrain_tooluse.py --model CKPT --tokenizer TOKDIR --train DIR/train.jsonl --validation DIR/validation.jsonl --out OUT --steps N
python orrery-zero/tooluse/eval_tooluse.py --policy module:callable --per-family 20 --in-distribution 10 --out result.json
```

Tests: `PYTHONPATH=. python -m pytest orrery-zero/tooluse/test_tooluse.py -q` (about a minute; needs bash, uses pwsh, git,
g++ and csc when present, and skips what is missing).

Isolated execution (Windows Sandbox / WSL) of model code: see `orrery-zero/exec_isolation/README.md`.
