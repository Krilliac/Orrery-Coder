# Native workspace repair experiment, round four

This directory records the bounded main-workstation training recipe and source
identities for round four. Run its commands from the private Orrery repository
root using Python 3.12 and the repository's training/test requirements. The scripts
import the checked-out `orrery` package.

`FINGERPRINTS.json` records the actual mixed training/validation hashes, aggregate
counts, original experiment script hashes and the original 538M parent identity.
The scripts here have configurable file locations. Their source hash differs from
the original experiment where arguments replaced workstation-specific paths.

## Inputs to supply

The publication contains source recipes and aggregate identities. Historical
training JSONL, private evaluation fixtures, trajectories, generated model weights
and the 538M parent export must be supplied separately for an exact rerun.

| Input role | Required local artifact |
|---|---|
| Dense parent | The 537,997,312-parameter foundation-03 native instruction-tuned export matching `parent_checkpoint.export_integrity_sha256` |
| Prior training replay | Existing `runs/foundation-03/sft-data/train.jsonl` and `dev.jsonl`, with hashes in `FINGERPRINTS.json` |
| Mutation source | Previously verified NVIDIA OpenCodeInstruct training JSONL and its matching `receipts.jsonl` |
| Tokenizer | The original native 32,768-token tokenizer, matching the parent |
| Python test runtime | The repository's pinned CPython WASI guest and Wasmtime 51.0.0 |
| Mixed stages | Exact prepared `mix-repair` and `mix-new-clean` train/dev JSONL matching their recorded SHA-256 values |

The original mutation source and earlier replay already contributed to previous
training. Validation over those functions measures held-out mutation trajectories
within that history. It cannot establish a new blind coding score.

## Original curriculum generation and verification

Prepare the CPython guest with `python -m orrery.prepare_wasi --assets local-runs/eval`.
Use a fresh output directory for generation, and pass the same directory to the
independent replay and positive-target filter.

```powershell
python experiments/round04/curriculum_build.py --repo . --assets local-runs/eval --tokenizer checkpoints/dense-214m --out local-runs/round04/curriculum
python experiments/round04/curriculum_verify.py --repo . --assets local-runs/eval --tokenizer checkpoints/dense-214m --out local-runs/round04/curriculum
python experiments/round04/curriculum_seal.py --out local-runs/round04/curriculum
```

The original generator produced 150 workspaces across 15 algorithm families.
Twelve families / 120 workspaces formed training, while three families / 30
workspaces formed development. There were 75 multi-file examples and 30 actual
rejected-edit recovery histories. Every mutation failed before correction and
passed afterward in CPython WASI. Independent replay repeated all 1,020 actions
and another 300 WASI test calls. The positive filter retained 792 training and
198 development targets, omitting the deliberately rejected edits as targets
while retaining their runtime observations in subsequent recovery prefixes.

The native runtime system and tool observations are used verbatim. All original
curriculum rows fit 1,792 tokens, with a maximum of 1,698. A future generator run
must retain its own verification and file hashes. Runtime/library changes can
change serialized observations and resulting data identities.

## Provider-function mutation recipe

```powershell
python experiments/round04/mutation_build.py --repo . --source-root local-inputs/instruct-03 --assets local-runs/eval --out local-runs/round04/mutations
```

The source directory must contain the previously verified training JSONL and its
matching receipts. The original run admitted 400 distinct normalized function
families, creating 363 training and 37 validation trajectories. Each trajectory
contains five native action targets. The code passes its supplied provider tests
before mutation, the mutation fails a selected assertion, and the exact repair
passes the visible retest. The test generator and reference provider are shared,
so these checks establish agreement with those tests. See [attribution](ATTRIBUTION.md).

## Mixtures and bounded training

`mixture_build.py` accepts `--run-root`, `--model`, `--out-root`, and optional
`--extra curriculum <folder>` / `--extra mutations <folder>`. It reads prior
prepared replay from `<run-root>/runs/foundation-03/sft-data`. It binds the runtime
system prompt, excludes reserved validation identities, limits output actions to
192 tokens and limits prefixes to the same 2,048-token inference budget. It keeps
complete tool action/observation pairs when dropping old context.

```powershell
python experiments/round04/mixture_build.py new-clean --repo . --run-root local-inputs/prior-run --model local-inputs/parent-538m --out-root local-runs/round04 --extra curriculum local-runs/round04/curriculum --extra mutations local-runs/round04/mutations
```

The recorded first-stage repair mixture predates a split-filter correction in
the mixer. Its historical 3,112 training and 121 validation rows are separately
fingerprinted. Running the corrected mixer again may produce a different repair
mixture. Supply the historical prepared files for an exact first-stage rerun.
The corrected second-stage input contains 4,562 training and 474 validation rows.
Its additional cross-split checks recorded zero overlapping provider rows,
conversation prefixes, source identities, and normalized requests. Hashes and
per-action retention counts are in `FINGERPRINTS.json`.

```powershell
python experiments/round04/train.py repair --repo . --model local-inputs/parent-538m --mixture local-inputs/mix-repair --out local-runs/round04/sft-repair
python experiments/round04/train.py new-clean --repo . --model <verified-warm-export> --mixture local-inputs/mix-new-clean --out local-runs/round04/sft-new-clean
```

The first command writes `recipe-selection.json`; use its `selected` directory
as the second command's model. `--dry-run` verifies the supplied identities and
prints the command. Training requires the original mixed file hashes. A native
trained best export is selected when `best_step > 0`; otherwise the last trained
export is selected and that distinction is recorded.

Both phases use the main CUDA device, batch 2 with accumulation 3, physical
microbatch 1, 2,048-token context, padding multiple 32 and causal right padding.
Warm-up is capped at 360 updates / 390 training seconds, learning rate 0.000045,
warm-up 25 and seed 42011. Continuation is capped at 1,100 updates / 720 training
seconds, learning rate 0.000065, warm-up 55 and seed 42012. Both use weight decay
0.01 and 96 validation examples. Export/verification has separate bounded
wall-clock allowances. Hardware-dependent clock stops can yield a different
number of updates and weights.

`PROTOCOL.md` and `AUDIT-ADDENDUM.md` record the original experiment's development
selection and confirmation rules. The first second-stage attempt used a mixture
with three shared upstream identities and was excluded before selection. The
corrected continuation restarts from the sealed warm-up export. Root-level model
cards and evaluation documents hold measured outcomes and any release decision.
