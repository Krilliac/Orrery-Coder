# Conditional edit development probe

This diagnostic evaluates one generated action at the exact point the tutor has read the mutated function and received its failed visible test result. It uses all 37 mutation-validation families. The original teacher-provided history is reused byte-for-byte. The actor generates one greedy native tool action with a 192-token allowance. It can choose another tool, which is recorded as a non-edit result.

Each proposed edit is dispatched through real `WorkspaceTools` against a fresh copy of the mutant. Successful changes are checked by the existing CPython WASI judge on the two visible assertions and on **all** original provider assertions. Additional assertions stay outside the model prompt. The result records valid JSON, edit proposals, actual changes, exact-reference action/source, visible-test success and all-provider-test success separately.

The underlying functions came from the older OpenCodeInstruct training source, which prior models saw. These are conditional development measurements with teacher observations. They do not measure autonomous workspace success or new blind coding performance. The provider tests' completeness and correctness are not independently established.

Run only after the parent and final candidate have been frozen. `--freeze` requires a real selection record containing the following fields, with absolute model paths chosen by the parent integrator.

```json
{
  "candidate_selection_complete": true,
  "conditional_validation_sha256": "a34a03912206350e70ff549dce48a5946af64363d343538ece9365c444e76de7",
  "models": {
    "parent": "ABSOLUTE_PARENT_MODEL_PATH",
    "candidate": "ABSOLUTE_SELECTED_CANDIDATE_PATH"
  }
}
```

From the session workspace, use the same batch size and device for both runs.

```powershell
$py = 'C:/Users/Nathan/Desktop/astra_construct0/.venv-cuda/Scripts/python.exe'
& $py -B model-round04/conditional_eval/evaluate.py --model $parent --label parent --freeze $freeze --out model-round04/conditional_eval/parent --device cuda --batch-size 8
& $py -B model-round04/conditional_eval/evaluate.py --model $candidate --label candidate --freeze $freeze --out model-round04/conditional_eval/candidate --device cuda --batch-size 8
& $py -B model-round04/conditional_eval/compare.py --parent model-round04/conditional_eval/parent --candidate model-round04/conditional_eval/candidate --out model-round04/conditional_eval/comparison.json
```

The generation subprocess loads one model at a time, hashes its actual files, uses the native model placement/template/cache behavior and exits before CPU scoring starts. CUDA generation has a 220-second subprocess ceiling per model. Expected GPU use is roughly 30–110 seconds per model for the current small/medium candidates, approximately 1–4 minutes for the pair; that estimate is unmeasured for this particular probe. The parent owns the exclusive GPU slot and may reduce batch size identically if memory requires it. The script refuses oversized prompt histories and does not trim them.

`test_evaluate.py` passes five CPU checks. They verify the sealed 37-family mapping, a real reference edit, rejection of malformed/non-edit/no-op outputs, a candidate that passes the visible assertion but fails a withheld assertion, freeze identity checks and rejection of differing paired prompt tokens. No GPU evaluation was run while preparing this diagnostic.
