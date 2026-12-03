# Orrery source and checkpoint lineage

Use the `orrery/` package on this repository's `main` branch for training,
evaluation and workspace tools. Each checkpoint tag pins the model code,
configuration and tokenizer used to load that release. The three downloadable
weights and their evaluation results are listed in [README.md](README.md)
and [EVALUATION.md](EVALUATION.md).

| Source | What it contributes |
|---|---|
| Orrery Coder `bba57f2d3114e8bdc67470204c61d3f33ccdf540` | The 125-file starting tree for this integration, including dense and sparse training, FP8 and DirectML support, model growth, tool learning and its tests. |
| AG baseline `90ae5e169e2489f5923df7ed55c7b3de7d43dd81` | The original AG changes already belong to the Coder branch's Git ancestry. Its standalone source snapshot is on [sources/ag-baseline-90ae5e16](https://github.com/Krilliac/Orrery-Coder/tree/sources/ag-baseline-90ae5e16). |
| Desktop `astra_construct0/orrery` | All 19 audited source, documentation and test files match historical Git blobs after normalizing line endings. The [desktop snapshot](https://github.com/Krilliac/Orrery-Coder/tree/sources/ag-desktop-current) preserves the input versions. |
| Claude evaluator `4702004a`, research `0c0aaecb` | The downstream evaluator and tests, plus 13 research files, are included on main. The evaluator preserves the likelihood-scoring method, uses the current checkpoint configuration, and keeps sparse lookup tables on the CPU. [Intake and hashes](docs/research/INTAKE.json) |
| Performance branches and research worktrees | Alternate CUDA and DirectML implementations, historical results and uncommitted source variants are preserved under the `sources/` Git branches. The index records their source revisions, file hashes and disposition. [Archive index](https://github.com/Krilliac/Orrery-Coder/tree/sources/index) |
| Final coding experiment | The [historical timed-run scripts](https://github.com/Krilliac/Orrery-Coder/tree/sources/foundation-03-historical-timed-run) record the workstation recipe. Current entry points and setup commands are in the [coding runbook](orrery/CODING.md). |

## Which weights the coding model inherited

The starting point was Claude's dense `gate_1b_fp8` run, training step 6,000,
with 213,953,536 parameters and 196,608,000 tokens seen. A tensor-by-tensor
comparison matched all 180 unique stored tensors in the exported coding base,
and separately verified the tied output embedding. The original trainer state
has SHA-256 `7af27e3a6884a58b58068009ae53718e0b6161e7f7a724fca615709d8250cb7e`.
The base safetensors file has SHA-256
`ec189755d101b16015b7589c527c00af00ac398e607e75b0ffa7da56b4779ef6`.

The 1.142B and 3.056B releases are mixture-of-experts coding checkpoints.
The 9B-family experiment reached a 1.124B dense backbone. A 27B checkpoint
remains a future milestone. [Training provenance](FOUNDATION_PROVENANCE.md)

| Historical branches (`archive/`) & Round 04 | All 44 remote branches (`main`, `experiments/*`, and all 39 `sources/*` snapshot branches) are unified into `main` history, with clean source metadata and audit records preserved under [archive/sources-index/ARCHIVE_INDEX.json](archive/sources-index/ARCHIVE_INDEX.json), [BRANCH-AUDIT.json](orrery-round12/branches/BRANCH-AUDIT.json), and `experiments/round04/`. |
| Round 12 & `Orrery-Delta` | Implements [orrery/delta_core.py](orrery/delta_core.py), opt-in `--combine-step-stats` in `orrery/train_lm.py`, reproducible scripts/evaluations in [orrery-round12/RESULTS.md](orrery-round12/RESULTS.md), and the release summary in [releases/dense-1b-round12/README.md](releases/dense-1b-round12/README.md) without committing multi-GB weights. |

## Repeating the software checks

Install `requirements-test.txt` in a Python 3.12 environment with the PyTorch
build for the target hardware. For the CPython WASI checks, prepare the guest
and set its location before running pytest.

```powershell
python -m orrery.prepare_wasi --assets .\local-runs\eval
$env:ORRERY_WASM_ASSETS = (Resolve-Path .\local-runs\eval).Path
$env:ORRERY_WASI_RUNTIME = (Resolve-Path .\local-runs\eval\wasm\runtime).Path
python -m pytest -q -rs orrery/tests tests
```

The optional DirectML hardware checks use the separate environment described in
[the architecture README](orrery/README.md). The downstream smoke tests can
use a local release, tokenizer, trainer state and verified evaluation datasets
through `ORRERY_SMOKE_RELEASE`, `ORRERY_SMOKE_TOKENIZER`, `ORRERY_SMOKE_STATE`
and `ORRERY_EVAL_DATA`. Model weights, training data and generated evaluation
outputs have separate hashes and storage from the source branches.
