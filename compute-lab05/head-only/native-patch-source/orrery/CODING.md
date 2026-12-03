# Coding model operations

Run the commands from the repository root. The examples use PowerShell.
Install the inference requirements for chat, the training requirements for
data preparation and tuning, or the test requirements for the Python judge.
The checkpoint download uses your authenticated GitHub CLI.

```powershell
python -m pip install -r requirements-training.txt
python fetch_weights.py dense-214m
$model = (Resolve-Path checkpoints/dense-214m).Path
$run = Join-Path $PWD 'local-runs'
```

Use `moe-1b` or `moe-3b` as the download name for a sparse checkpoint.
Keep datasets and generated checkpoints under a working directory of your
choice. Examples below use `$run` for that directory. Training commands
expect you to supply the named training and validation files.
The release decision and held-out per-model results are in [EVALUATION.md](../EVALUATION.md).

## Training and inference artifacts

Each post-training export contains
`posttraining.json` and `export_integrity.json`. Its parent run contains
`metrics.jsonl` and resumable `state.pt`; `best` and `last` are inference-ready
exports with different selection semantics. Continued-pretraining exports carry
`training_origin.json`. Preserve these receipts alongside the checkpoint.

Sparse candidates require their own recorded provenance and comparisons. A
sparse optimizer-state checkpoint is not interchangeable with a dense trainer
state or a complete exported model.

## Ordinary coding conversation

```powershell
python -m orrery.coder_chat --model $model --interactive --device cuda --max-new-tokens 256
python -m orrery.coder_chat --model $model --prompt 'Explain this function and suggest a boundary test: def twice(x): return x + x' --device cpu
```

Interactive chat retains turns in memory; `/reset` clears them and `/exit`
finishes. `--messages-file conversation.json` accepts a JSON message list, or an
object containing `messages`, ending in a user turn. `--prompt-file` reads one
prompt. Generation defaults to greedy decoding (`--temperature 0`). Oversized
chat history is rejected; shorten it or reset. CPU is supported but may be slow.
`coder_chat` generates text: it does not execute a proposed patch or run tests.
The optional `--retrieval-index` adds local training examples as context; record
its use when comparing answers or evaluating a checkpoint.

## Model-directed workspace work

`coder_workspace_session` copies explicitly named project files into a new
session directory. Supply a request such as:

```json
{
  "goal": "Fix twice so negative inputs also preserve their sign.",
  "files": ["maths.py"],
  "python_entry": "maths.py",
  "tests": ["assert twice(-3) == -6", "assert twice(4) == 8"]
}
```

For the WASI judge, install its dependencies and prepare the guest once.
The installer checks the upstream archive and each guest file against the judge's
pinned digests. An already-downloaded archive can be supplied with `--archive`.

```powershell
python -m pip install -r requirements-test.txt
python -m orrery.prepare_wasi --assets "$run/eval"
```

The assertions should match the actual module's API. `python_entry` must be a
declared Python file. Save the request outside the source checkout, then run:

```powershell
python -m orrery.coder_workspace_session --model $model --workspace 'D:/my-project' --request 'D:/my-request.json' --assets "$run/eval" --out "$run/runs/my-session-01" --device cuda --max-actions 12
```

Review `changes.patch`, the copied `workspace/`, and `session.json` before
applying changes to the original project. This command does not apply the patch
to the original checkout. It performs a final public-test check; exit 0 requires
both a model `complete` status and passing supplied assertions. That establishes
only the tested contract. Private-session records are marked ineligible for
training by default.

The model emits one JSON action at a time: `shell`, `read`, `edit`, `docs`,
`tests`, or `final`. `docs` searches the local reference library. `edit` replaces
one uniquely matched literal string in an existing declared file. `tests` invokes
the host-configured test runner; the workspace-session runner executes Python
code and the supplied assertions in CPython WASI, not the host Python interpreter.

Shell inspection uses a temporary copy containing declared files. The accepted
argument shapes are deliberately small:

| Dialect | Accepted forms |
| --- | --- |
| `bash`, `sh` | `pwd`; `ls [directory]`; `cat path`; `grep -F pattern path` (`-Fn` also accepted) |
| `powershell` | `Get-Location`; `Get-ChildItem [directory]`; `Get-Content path`; `Select-String -SimpleMatch pattern path` |

Arguments are literal arrays; arbitrary programs, pipelines, redirects, shell
scripts, package installs, compilers, and host test commands are not accepted.
The requested interpreter must exist at the implementation's configured local
path. `WorkspaceTools` is an action allowlist, not an OS sandbox; embedding it
elsewhere requires a trusted test runner with its own execution boundary.

## Training from real checkpoints

To export a continued-pretraining trainer state, use its matching tokenizer and
a fresh destination. The exporter checks the tokenizer hash, recorded model
configuration, vocabulary size, strict weight loading, and finite parameters:

```powershell
python -m orrery.export_training_core --state "$run/runs/code-cpt-v2/state.pt" --tokenizer "$run/base" --out "$run/runs/cpt-export-new"
```

That command loads actual saved weights; it does not fabricate a small model for
the next stage. Existing post-training `best`/`last` exports can be passed
directly to `--model` without re-exporting their optimizer state.

Ordinary SFT accepts `prompt`/`response` or supported message conversations and
trains assistant targets. For an explicitly bounded additional run:

```powershell
python -m orrery.posttrain_code --model $model --train "$run/data/reliability/train.jsonl" --validation "$run/data/reliability/validation.jsonl" --out "$run/runs/reliability-example" --steps 100 --batch-size 1 --grad-accum 4 --max-length 1024 --device cuda
```

Those step and batch settings are examples, not an established optimum.
Reliability data are original synthetic situations; their manifest records
provenance, family-separated splits, hashes, and limitations. They are not
observations of a real project's tests.

Native tool dialogues require `--tool-dialogues`, which permits tool observation
roles and targets assistant JSON actions. Use the current version named by
`data/tool-dialogues/CURRENT.json`; at this writing it points to `v2`:

```powershell
python -m orrery.posttrain_code --model $model --train "$run/data/tool-dialogues/v2/train.jsonl" --validation "$run/data/tool-dialogues/v2/dev.jsonl" --out "$run/runs/tools-example" --steps 100 --batch-size 1 --grad-accum 4 --max-length 1024 --tool-dialogues --device cuda
```

For preference training, records need distinct `prompt`, `chosen`, and `rejected`
strings. `posttrain_preferences` runs DPO against a frozen reference (defaulting
to the initial `--model`). Example with the local grounded preference dataset:

```powershell
python -m orrery.posttrain_preferences --model $model --reference $model --train "$run/data/preference-main/train.jsonl" --validation "$run/data/preference-main/dev.jsonl" --out "$run/runs/preferences-example" --steps 100 --batch-size 1 --grad-accum 4 --max-length 512 --device cuda
```

Both trainers support `--resume path/to/state.pt` with the original run's data
and configuration; mismatches are checked. `--stop-after-step` permits a bounded
stop while retaining the planned schedule. Validation loss, DPO accuracy, and
reward margin are training measurements, not coding-success or calibration
measurements. Keep evaluation-only prompts, traces, and answers out of training.

## Independent evaluation and calibration

```powershell
python -m orrery.evaluate_coding_release --model $model --assets "$run/eval" --out "$run/runs/release-eval-new" --device cuda --batch-size 4
python -m orrery.tool_agent --model $model --assets "$run/eval" --out "$run/runs/tool-eval-new" --device cuda --max-actions 12
```

The coding release runner defaults to `custom`, `mbpp`, `repairs`, and
`cpp-csharp`; `--suites dev` runs the development suite instead. It writes
completion JSONL, `generation.json` with model/prompt hashes and decoding
settings, and suite-specific scoring output. Required pinned WASI and
multilanguage judge assets must already exist locally.

The tool runner writes per-task traces and `summary.json`, including objective
passes, confidence coverage, Brier score, and confidence bands. Its independently
graded outcome reward is +1 for success and -1 for failure. A final confidence
label maps to low=0.25, medium=0.60, high=0.90; Brier is `(confidence - success)^2`
and confidence-adjusted reward is outcome minus Brier. Lower Brier is better.
Missing confidence has no Brier value and is reported through coverage; it is
not evidence of good calibration. Exploration alone earns no success reward.
These are evaluation scores, not an online reward-learning loop.

Compare checkpoints using the same prompts, judge assets, decoding settings,
and retrieval conditions. Report success counts with denominators and distinguish
training validation, development selection, final suite results, and ordinary
project-session assertions. Consult [EVALUATION.md](../EVALUATION.md) for
what actually finished; the commands above do not imply those outcomes.

## Solve a function using visible tests

The release launcher opens coding chat by default. A function request supplies a prompt and Python assertions. Orrery can revise its answer using diagnostics from the WASI interpreter. A successful session writes the tested source to `verified.py`. Every session writes `report.json` with the attempts and outcomes.

```powershell
& "$run/release/Use-Orrery.ps1" -Request "$run/release/example-function.json"
```

## Offline learning from verified practice

Run this command from the worktree with the training Python environment active. Each round uses fresh inputs from original training fixtures. It records the actual model actions, executes the checks, and builds a separate candidate using verified action targets and ordinary coding replay. The incumbent and candidate are then scored on disjoint development tasks. The new directory's `selected.json` identifies which checkpoint earned selection.

```powershell
python -m orrery.practice_candidate --model $model --data "$run/data" --assets "$run/eval" --out "$run/runs/practice-round-1" --round 1 --minutes 30 --steps 60 --device cuda
```

A successful repair earns +1, a failed or unsupported completion earns −1, and an evidence-backed request for missing information earns 0. Action targets preserve their origin as successful student behavior or separately replayed teacher corrections. The replay importer excludes student-written final narratives because passing tests validate behavior and cannot establish the truth of every sentence in a summary.

The confidence calibrator estimates a success frequency for each confidence band using development cases from the same checkpoint. The release launcher can attach the matching calibration to workspace sessions. An empty band yields an unavailable estimate. Each forecast records the number of observations behind it, and the independent scoring report includes coverage and Brier score.
