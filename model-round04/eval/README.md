# Round 04 confirmation suite

This folder contains ten original workspace debugging fixtures authored without
reading the training mixture. The whole set is reserved for confirmation after
candidate selection. Use the established development suites to choose a model.
Freeze a selection record before running this adapter. Its exact bytes and the
actual model identity are retained with every confirmation result.

The host-only suite JSON contains reference edits, deliberate incorrect fixes
and private assertions. Expose only each task's prompt, public manifest and
materialized workspace to the actor. Evaluation traces remain ineligible for
training. Keep this directory outside training inputs.

The WASI verification established that all ten broken initial states fail, all
ten reference trajectories pass, and all ten deliberately brittle fixes pass
the visible examples while failing the private assertions. Each reference uses
at most seven tool actions, below the model's twelve-action limit. File reads,
native allowed-shell actions, literal edits and test execution use the existing
Orrery tool implementations. Guest tests run through the pinned CPython WASI
runtime.

After recording the candidate decision, run from the workspace root with the
existing CUDA Python interpreter. The output directory must be new.

```powershell
& 'C:/Users/Nathan/Desktop/astra_construct0/.venv-cuda/Scripts/python.exe' `
  model-round04/eval/evaluate.py --model $model --label $label --out $newOutput `
  --selection-receipt $frozenDecision --device cuda
```

Use identical decoding, tool mode and action limits for baseline and candidate.
Default execution is the unassisted existing actor, twelve actions, greedy
192-token actions. The explicit `--recover-literal-edits` option enables the
existing separately labelled recovery mode for a separately identified harness
comparison. `--repo` and `--assets` can point at another verified local checkout
or judge asset directory.

`SEALED.json` binds the first successful verifier receipt and fixture bytes.
The runner refuses changes to any sealed file. `verification.json` records the
actual WASI provenance and outcome of each reference and counterexample. No
candidate model has been loaded or evaluated by the authoring lane.
