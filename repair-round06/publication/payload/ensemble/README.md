`select.py` selects edits from trusted authored public-case JSON and saved proposal JSONL. It runs Python assertions through Orrery's verified WASI interpreter. It writes chosen source and public-test receipts to JSON; it never applies edits to a user checkout. Direct candidate text is never executed on the host. No model or GPU is loaded.

Example from the workspace root:

```powershell
python repair-round06/ensemble/select.py --mode 2+2 --cases repair-round06/eval/prepared-public.json --protocol repair-round06/eval/protocol.json --ids r6-01,r6-02,r6-03,r6-04,r6-05,r6-06 --main repair-round06/paired-latency/main/candidates.jsonl --node repair-round06/node/latency/candidates.jsonl --orrery-root D:/CodexScratch/orrery-coder-20261201/worktree --wasm-runtime D:/CodexScratch/orrery-coder-20261201/eval/wasm/runtime --wasm-site D:/CodexScratch/orrery-coder-20261201/eval/wasm/runtime-env/Lib/site-packages --out selected.json
```

Set `--orrery-root` to the directory containing the installed Orrery package; `--wasm-runtime` to its verified CPython WASI runtime. `--wasm-site` is optional when the required Wasmtime version is installed in the Python environment. These locations are deployment inputs. The selector itself contains no workstation-specific paths.

Use `--mode solo4 --main ...` to select four main proposals with the same public-test rule. Candidate IDs must exactly match the selected cases. Adjacent `generation.json` receipts are checked when present. `--protocol` verifies the case file seal and accepts the sealed public/prepared public hash in generation receipts. When both pools supply prompt token hashes, they must match. An already passing original is preserved; otherwise the fixed 2+2 order is main0, node0, main1, node1. If no proposal passes, output explicitly records the greedy fallback and its failed public result.

The actual six-task latency pools scored 0/6 public and 0/6 hidden for both modes. Selector wall time: 2+2 2.226 seconds; solo4 2.224 seconds. `verification.json` grades only the already frozen selected outputs. These timings include judge startup and CPU checking; they are separate from model generation and transport.
