# Orrery project memory

Use this directory with Python 3.11 or later on Windows x64. The client includes a five-fact project snapshot, a scoped SQLite store, and a pinned CPython/WASI evaluator for supported Python experiments. Local fact recall works with the standard library. A live model is needed for the `ask` command. The model file and Sonder Inference run separately.

## Recall and discover

Run these commands from the extracted client directory. Choose a new directory for the first restore.

```powershell
python -I -B orrery.py restore --state .\my-orrery-project
python -I -B orrery.py recall --state .\my-orrery-project "How many development functions had the correct line ranked first?"
python -I -B orrery.py recall --state .\my-orrery-project "docs: bisect.bisect_right"
python -I -B orrery.py recall --state .\my-orrery-project "probe: statistics.median([5,8,12,20])"
```

The first factual answer is `24`. The median probe returns `10.0`. On a first supported probe, the client checks the expression twice in the restricted WASI runtime and stores its result and evidence. On a later call it rechecks the source fingerprint. Documentation discovery reads from the installed Python standard library. Both operations run locally and use the chosen project directory.

## Ask through Sonder

Use the model alias and loopback port printed by your Sonder launcher. In this example the alias is `orrery-cpu-r08` and the port is `18437`.

```powershell
python -I -B orrery.py ask --state .\my-orrery-project --model orrery-cpu-r08 --port 18437 "How many development functions had the correct line ranked first?"
python -I -B orrery.py ask --mode model --state .\my-orrery-project --model orrery-cpu-r08 --port 18437 --max-tokens 120 "How many development functions had the correct line ranked first?"
```

In the first command the client retrieves evidence, sends a compact question with that evidence to Sonder and returns both the recorded value and the model's own text. The second command gives the model the choice of calling `docs` or answering directly. It records each model-authored query, the returned evidence and the final answer. A malformed action ends the episode. Inspect `model_answer` and `calls` to see whether the model actually used the source. Each episode has at most three generations.

The optional `ask --mode compatible` also uses a model-authored lookup. A docs call may include the response annotations `confidence` or `status: complete`. The client records those annotations, dispatches the original query text and retains the original action in the model's message history. Other extra arguments are rejected. Use `--mode model` for strict tool-schema measurements.

## Move the memory and prepare training data

```powershell
python -I -B orrery.py snapshot --state .\my-orrery-project --out .\my-orrery-memory.zip
python -I -B orrery.py restore --bundle .\my-orrery-memory.zip --state .\new-location
python -I -B orrery.py training-data --state .\new-location .\verified.jsonl
python -I -B orrery.py verify-training-data --state .\new-location .\verified.jsonl
```

The ZIP carries selected sources, their integrity manifest and reproducible discoveries. Restore checks those sources and repeats the discoveries locally. Its receipt shows whether each answer and source fingerprint matched. Use `--scope` when restoring a snapshot that belongs to another named project. The new state directory contains its own databases.

Each training row contains a project-scoped question, a docs action, a verified tool result and a proposed supervised answer. Run verification immediately before training. A changed source or modified conversation invalidates its row. The exporter uses the approved source records. Chat history is outside the export. An optimizer run, evaluation on fresh questions and a new model release are separate operations.

The `runtime/eval/wasm` directory contains the pinned interpreter, Wasmtime Windows runtime metadata, third-party license files and the upstream source manifest. The package-level `SHA256SUMS.json` records the distributed files.
