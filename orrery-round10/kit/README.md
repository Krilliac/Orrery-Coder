# Run Orrery with local project memory

Extract the whole archive before running a command. It includes two F16 GGUFs, project memory, the client and the tested soft-cap-aware CPU adapter for Sonder. The coding model is the default. The memory experiment learned to initiate documentation lookups and answer from their results. Its coding and generalization scores kept it out of the default release.

On Nathan's workstation, use Windows x64 Python 3.12 with NumPy, the existing Sonder Inference executable and the matching Prism b12128 llama.cpp CPU DLL directory. The launcher accepts `--si-binary` and `--runtime-dir` when those components are installed elsewhere. The underlying runner verifies the GGUF and native loader identities. The inference binaries, Python and NumPy are separate installation prerequisites.

### Load and ask

```powershell
python -I -B kit.py restore
python -I -B kit.py recall "How many development functions had the correct line ranked first?"
python -I -B kit.py serve --model memory-experiment --minutes 25
```

The first command restores ten project facts and rechecks a saved stdlib experiment. The five new facts come from this round's training and live evaluation receipts. The second command reads the line-locator score and returns `24`. The third runs an isolated model instance in that terminal. Once it prints the ready address, open another terminal in the extracted directory.

```powershell
python -I -B kit.py ask "How many development functions had the correct line ranked first?"
python -I -B kit.py stop
```

The ask command returns the model's own actions and answer. The host reliably recalled the stored score of 24. The experimental model produced a malformed lookup on this real project question in one live check. Its separate live test on a synthetic project correctly retrieved 37, abstained on a missing setting and retrieved 61 after the source changed. Use `--mode compatible` to accept recognized response annotations on documentation queries, or `--mode assisted` to let the client supply evidence first. For the coding model, run `python -I -B kit.py serve --model coding` and use the reported OpenAI-compatible Sonder endpoint. Both model files can also be opened in another compatible Qwen3 GGUF application. Stock Qwen3 loaders omit Orrery's final-logit soft cap and can produce different token probabilities. The included CPU adapter applies the cap before choosing each token.

### Take the memory to another session

```powershell
python -I -B client/orrery.py recall --state project-memory "docs: statistics.median"
python -I -B client/orrery.py snapshot --state project-memory --out updated-memory.zip
python -I -B client/orrery.py training-data --state project-memory verified-examples.jsonl
python -I -B client/orrery.py verify-training-data --state project-memory verified-examples.jsonl
```

The memory snapshot carries selected verified facts and reproducible discoveries. Restoring it in another session rechecks their sources and makes them available immediately. The JSONL is supervised training input. Changing the weights requires training and evaluating a new candidate.
