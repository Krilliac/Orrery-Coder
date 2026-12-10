# Independent round11 final evaluation

> **Archival note.** The evaluator scripts that used to live here (`evaluate.py`, `audit.py`, `prepare*.py`, `common.py`) were removed because they depended on earlier rounds that are no longer in the tree. They remain in git history up to and including commit `8057802`. This directory keeps the frozen data and result files that the decontamination tooling reads; the commands below are historical.

This directory owns a sealed final set. Read its data after a checkpoint has been selected using separate development data. The source files contain 14 source-backed facts across four scopes, four missing-fact questions, two explicitly supplied direct answers, four Python repair tasks and four working controls. Twelve facts come from synthetic project configuration fixtures with realistic setting types. The other two facts are Python behavior checked in WASI. They are new to this training round. Report these results separately from the existing historical regression checks.

The oracle has executed every Python reference and each broken/reference coding pair in the pinned CPython/WASI runtime. Every positive question's exact request reached its intended source record through the current strict lookup interface. Each missing question returned no supported record. `ORACLE.json` records the checks; `FROZEN.json` binds the sources, facts, questions and coding tests.

## Caller-owned inference

Load `evaluate.py` by its explicit path using `importlib.util.spec_from_file_location`. Its imports use its own `common.py`, so it does not collide with a trainer's module of that name. Then call `evaluate(actor, out, identity={...})`. `actor(messages)` returns the raw string from the real selected model. It should use deterministic greedy generation, preserve the complete messages and allow up to 240 new tokens. `out` must be a new directory.

No model is loaded on import. The caller can reuse an already loaded backbone for both the development checkpoint and the final evaluation. The evaluator replaces the system message with the existing QA policy and active scope for question episodes. Coding uses the original tool policy, real read/test observations and a single model-generated edit or final action. It dispatches literal edits through `WorkspaceTools`, then runs the resulting code against the visible and held-back assertions in WASI.

`evaluate` verifies the data and implementation seals before and after a run, records original raw generations and tool observations, and writes `questions.json`, `coding.json`, and `RESULT.json`. It fills no model queries or answers, applies no schema normalization, and uses no constrained decoder. `audit.py OUTPUT_DIRECTORY` reparses all raw actions, repeats source lookups, reapplies literal edits and executes the code again without loading a model.

The optional CLI loads one native checkpoint on CPU, with an optional compatible rank8 adapter. CUDA use is reserved for a caller that explicitly owns the GPU.

```powershell
python -B orrery-round11/evaluation/evaluate.py --model MODEL_DIRECTORY --out NEW_RESULT_DIRECTORY
python -B orrery-round11/evaluation/audit.py NEW_RESULT_DIRECTORY
```

Reserved coding families are `compress_adjacent_runs`, `chunk_full_groups`, `lookup_pairs_last_wins`, and `rotate_right_modulo`. The training lane received these exclusions before constructing its data. It received only this public interface and corpus sizes before checkpoint selection. The four working controls deliberately share the four repair families, so they measure preservation rather than four additional independent domains. The questions, scope values and literal task files were constructed in this round. Their common Python operations may overlap with earlier pretraining material; these files do not establish pretraining-level novelty. CPU baseline output is native float32. A candidate evaluated with BF16 should retain that precision label in its model identity.
