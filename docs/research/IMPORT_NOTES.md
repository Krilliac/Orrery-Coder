# Evaluation and research intake

Imported `orrery/eval_downstream.py` and its matching test from original commit `4702004a80be455225456ff26dfe7fa42cb22825`, plus13 research files from `0c0aaecb52b4fdf936be86d63a8c3ffd851ec58b`. `INTAKE.json` records every source and destination SHA256. Existing source, root documentation, dependency manifests, model, trainer and optimizer files were left untouched.

Two compatibility adaptations were necessary: evaluation now casts dtype and delegates device placement to the current trainer helper, preserving the CPU Engram table; training-state loading prefers the current full `model_config` record, retaining explicit config-directory and legacy architecture fallbacks. Every other production function, including continuation likelihood, character normalization, BOS-preserving truncation and stable batching, has the same AST fingerprint as its source.

The source research methodology and numerical results remain historical evidence. Each Markdown file links to the source/status note, machine-specific benchmark paths use role placeholders, all local research links resolve, and the original SVG is unchanged. Existing `build_holdout.py` and `score_docs.py` were already part of the clean baseline and were not reimported.

Validation:21 CPU tests passed;2 optional real-release/state smoke tests were skipped because external assets were absent. The added placement cases use CPU fakes, not actual CUDA execution. Both `python -m orrery.eval_downstream --help` and the direct script help returned successfully. No benchmark dataset was downloaded, no external model was evaluated, and no training or GPU work ran. These checks establish package/API compatibility, not a new model-quality result.
