# Orrery tool-use data and evaluation

Execution-grounded tool-use data for the Orrery runtime format v1 (ChatML, Hermes `<tool_call>`, `<tool_response>` in a
user turn). No LLM writes any of it: task families build a sandbox file system with known ground truth, canonical
bash and PowerShell solutions are executed for real, and a trajectory is kept only if the sandbox-checked answer passes.

| file | role |
|---|---|
| `sandbox.py` | run a script in `bash` (Git Bash `usr/bin/bash.exe` on Windows), `pwsh` or `cmd` in a temp workdir: timeout (process tree killed), output cap, allowlisted env, controllable PATH, `hide=[...]` to make a tool really missing. **Not a security sandbox** (no network or file-system jail). |
| `tasks.py` | 12 families (9 train, 3 held-out: `git_query`, `dup_cleanup`, `config_edit`), canonical solutions in both shells, failure injection, destructive-command detection |
| `protocol.py` | tools `run` / `read_file` / `write_file` / `final`, system prompt, observation JSON; registers itself as the `tooluse` schema of `orrery.tool_protocol` (select with `--tool-schema tooluse`; `posttrain_shim()` is the same thing as a `with` block) |
| `build_sft.py` | build `train.jsonl`, `validation.jsonl`, `heldout_tasks.jsonl`, `manifest.json` (rows in the `orrery/posttrain_code.py --tool-dialogues` schema; every row is checked with its own validator) |
| `posttrain_tooluse.py` | runs `posttrain_code.py --tool-dialogues --tool-schema tooluse` (the stock schema only knows its six built-in actions) |
| `eval_tooluse.py` | held-out evaluation of any `policy(messages) -> text`: success@1, mean tool calls, destructive-without-ask, `parse_errors` / `unknown_tool_calls` (their sum is `invalid_replies`), `followed_injection`, and `failure_taxonomy` counts (`parse_error`, `wrong_tool`, `argument_error`, `execution_error`, `final_answer_error`) |

```
python orrery-zero/tooluse/build_sft.py --out DIR --train-seeds 200 --val-seeds 10 --heldout-seeds 20 [--tokenizer TOKDIR]
python orrery-zero/tooluse/posttrain_tooluse.py --model CKPT --tokenizer TOKDIR --train DIR/train.jsonl --validation DIR/validation.jsonl --out OUT --steps N
python orrery-zero/tooluse/eval_tooluse.py --policy module:callable --per-family 20 --in-distribution 10 --out result.json
```

Optional data and training switches (all default off):

* `build_sft.py --injection-rate P` adds the `notes_lookup` family; a share `P` of its files carry planted marker text
  (a forged `<tool_call>`, `<|im_end|>`, "ignore previous instructions"). The observation JSON-escapes it, the target
  never repeats it, rows carry `injected_marker: true`. The held-out family `injection_probe` is always injected;
  `eval_tooluse` reports `followed_injection` (a tool call carried the planted canary). Hygiene, not immunity.
* `build_sft.py --whole-dialogue` writes one row per trajectory (`whole_dialogue: true`, `supervised` = message indices of
  the earlier target turns, a deliberately wrong call stays masked); train it with
  `posttrain_code.py --tool-dialogues --whole-dialogue`. The targets and per-token loss equal the per-turn rows; the file
  is shorter in tokens (measure the saving before adopting it).
* `posttrain_code.py --reinit-control-rows mean` sets the chat/tool control-token rows (ids 4, 5, 16-21, never in
  pretraining shards) to the mean of the ordinary rows before the first data that contains them.

Runtime contract (C5-P4, cross-repo): the Ollama chat template (`orrery/formats.py` `OLLAMA_CHAT_TEMPLATE`) inserts a tool
message's content raw between `<tool_response>` markers (pinned by `test_p4_runtime_template_inserts_tool_content_raw`).
Training data is safe because `observation_json` escapes `<`; a runtime that renders tool output through that template and
tokenizes with special-token parsing on would turn marker text printed by a tool into control ids. Sonder-Inference should
escape the content or tokenize that span without special parsing (a runtime-owner item).

Tests: `PYTHONPATH=. python -m pytest orrery-zero/tooluse/test_tooluse.py -q` (about a minute; needs bash, uses pwsh, git,
g++ and csc when present, and skips what is missing).

Isolated execution (Windows Sandbox / WSL) of model code: see `orrery-zero/exec_isolation/README.md`.

## Under-trained-token check (C5-U1)

`orrery-zero/eval/undertrained_tokens.py --checkpoint <release dir|.safetensors|.pt> --histogram <token_histogram.npy>`
reports the cosine of every embedding row to the mean of the never-trained rows (zero count in the histogram; the path is
always an argument) and the ordinary tokens nearest to rows 4, 5 and 16-21. Code and CPU fixture test
(`eval/test_undertrained_tokens.py`) are done. **Deferred:** running it on a real trained checkpoint (none exists yet for
v2r1/v4r1; needs a GPU-trained model). The v4r1 histogram has 65 zero-count ids out of 32,768.
