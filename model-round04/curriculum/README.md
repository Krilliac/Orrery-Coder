# Executed workspace curriculum, round four

Use `sft-train.jsonl` and `sft-dev.jsonl` for native `--tool-dialogues` training.
The dataset has 120 training workspaces across 12 algorithm families and 30
development workspaces across three entirely separate families. All 150 bugs
failed the supplied CPython WASI assertions before correction and passed after
correction. Half the workspaces use imports between two project files.

There are 792 positive training decisions and 198 positive development decisions.
The exact runtime `TOOL_SYSTEM`, `parse_action`, `WorkspaceTools`,
`workspace_test_runner`, and `observation_content` produced their messages and
observations. Every example fits 1,792 tokens including the answer. At a
1,536-token training limit, 772 training decisions fit. At 1,024, 504 fit.
The maximum observed length is 1,698 tokens. No example needed history trimming.

Thirty trajectories contain an actual rejected literal edit, followed by a fresh
read, a correct edit, and passing tests. The rejected actions remain in the
execution evidence and later conversation prefixes. They are excluded as positive
supervised targets. The full `train.jsonl` and `dev.jsonl` preserve all 1,020
executed decisions; the `sft-` files omit the 30 deliberately mistaken targets.

The fixtures are original mechanistic tasks covering sequence transforms,
boundary arithmetic, dictionary value handling, strings and numeric operations.
They do not demonstrate trained-model performance. Repeated variants share an
algorithm family. Family separation is enforced for this curriculum. This does
not establish semantic separation from every earlier training or evaluation task.

`build.py` ran 300 real WASI test calls, producing 150 failing-then-passing pairs.
`verify.py` independently replayed every action and made 300 further WASI calls.
`verification.json` records all 150 replay outcomes, while `READY.json` binds the
training files, source scripts and receipts by SHA-256. All generated workspaces
were temporary, and the original project source stayed unchanged.

The generation and replay ran only on the CPU. No external source download,
model inference, GPU training, Node1 action, or blind evaluation fixture was used.
