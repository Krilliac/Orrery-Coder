# Experiment ladder

`run_ladder.py` runs the small-model experiments defined in `rungs.json` (one receipt per rung and seed) and prints a
KEEP / DROP / TIE summary. The proxy model is `zero-core-62m-gqa` (61,884,928 parameters at vocabulary 32,768), 50 M
tokens, sequence 2,048, batch 8 x accumulation 2 (32,768 tokens per step), seeds 1337 and 2027. Full rules are in the
`notes` of `rungs.json` and the header of `run_ladder.py`.

Commands are run from the repository root (`--rungs` is a path relative to it). Data and output directories default to
folders under `<WORK_ROOT>` (the data root, or `ORRERY_WORK_ROOT`); substitute your own. These runs are **prepared, not run**.
Baseline receipts (`Q0`, `Q0L`) may already exist under the output directory, and the runner reuses a MEASURED receipt
whose spec hash matches instead of re-running it (`--force` re-runs).
They support the research items in [docs/STAGE2_PLAN.md](../../docs/STAGE2_PLAN.md#9-later-research-not-part-of-stage-2),
and neither is part of Stage 2 itself.

## Ablation: recurrent depth (`Q11`)

* **What:** `num_recursions = 2`, `max_recursions = 2`, `use_loop_cond = true`. The whole trunk is run twice with shared
  weights. Parameters: 61,886,976 against 61,884,928 for the baseline (+2,048, the loop conditioning). Same 50 M tokens.
  Not exportable to GGUF (`export_gguf.py` refuses `num_recursions > 1`); the rung is marked `export_cost: true`.
* **Baseline:** `Q0` (code-only shards, tokenizer `tok32k_code_v2`).
* **Launch (the default data and tokenizer paths are the code-only ones):**

  ```
  python orrery-zero/ladder/run_ladder.py --rungs orrery-zero/ladder/rungs.json --only Q0 Q11 --seeds 1337 2027
  python orrery-zero/ladder/run_ladder.py --rungs orrery-zero/ladder/rungs.json --only Q0 Q11 --summarize --metric auto
  ```

  A third seed (3407, which `Q0` already lists) is needed before a KEEP or DROP is more than provisional.
* **Expected wall time:** about twice the baseline per token, because the trunk runs twice. The repository has no
  measured 62M tokens-per-second figure; the nearest number is 52 k tokens/s for the 150M model on the RTX 5070 Ti
  (`rungs.json`, group D). That would put the 62M baseline at roughly 16 minutes or less per seed and `Q11` at about 32
  minutes or less per seed. **This is an estimate, not a measurement**; the first receipt records the real
  `warm_tok_s`.
* **Compare:** `val_bpb` at the trained window (`--metric val`) and held-out bpb (`--metric heldout`), paired by seed,
  `Q0 - Q11`. Because `Q11` is `export_cost`, KEEP needs a mean gain above max(mult(n) x spread, 0.006) (twice the 0.003
  floor) and every paired seed must gain. Also read warm tokens/s: the cost is about 2x FLOPs per token. Equal tokens is not
  equal compute, so a win here must be re-run against `Q0` at double the tokens before it counts (see the `Q11` note in
  `rungs.json`).

## Ablation: squared-ReLU MLP (`B1_relu2`)

* **What:** `mlp_act = relu2` (non-gated squared ReLU) with `intermediate_size = 2112` in place of SwiGLU at 1,408.
  2 x d x 2,112 equals 3 x d x 1,408, so the parameter count is identical to the baseline: 61,884,928. Same 50 M tokens.
  The model code supports this switch (`OrreryConfig.mlp_act`), so no model code was added. Both exporters refuse it.
* **Baseline:** `Q0L` (the same model, scored per language on the same held-out sets as `B1_relu2`, which uses the
  multi-language shards `pretrain_shards_ml_v2` and tokenizer `tok32k_ml_v2`). Do not compare it with `Q0`: the data
  differs.
* **Launch:**

  ```
  python orrery-zero/ladder/run_ladder.py --rungs orrery-zero/ladder/rungs.json --only Q0L B1_relu2 --seeds 1337 2027 \
      --data-dir <WORK_ROOT>/orrery-zero/pretrain_shards_ml_v2 --tokenizer-dir <WORK_ROOT>/orrery-zero/tokenizer/tok32k_ml_v2
  python orrery-zero/ladder/run_ladder.py --rungs orrery-zero/ladder/rungs.json --only Q0L B1_relu2 --summarize --metric lang_macro \
      --data-dir <WORK_ROOT>/orrery-zero/pretrain_shards_ml_v2 --tokenizer-dir <WORK_ROOT>/orrery-zero/tokenizer/tok32k_ml_v2
  ```

* **Expected wall time:** about the same as the baseline per token (same parameter count, one fewer matrix per MLP).
  Using the same rough estimate as above, around 16 minutes or less per seed; unmeasured.
* **Compare:** `lang_macro` held-out bpb, paired by seed, `Q0L - B1_relu2`. `B1_relu2` is marked `export_cost`, so KEEP
  needs a mean gain above max(mult(n) x spread, 0.006) and every paired seed must gain.

The decision rule, floors and the meaning of KEEP, DROP and TIE are defined in the `notes` of `rungs.json`.
