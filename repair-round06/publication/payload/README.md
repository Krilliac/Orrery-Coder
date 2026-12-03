# Repair preference experiment 06

For the four-proposal ensemble, generate one greedy and one sampled response per task on each machine. On the RTX use `experiment.py generate --samples 1`. On the second worker use `second_worker.py --tag concurrent --samples 1 --public PUBLIC_CASES --out NEW_DIRECTORY`. Its separate `latency` mode reproduces the six-task timing trial. On the scoring host, `ensemble/select.py` reads both JSONL outputs, preserves already-passing originals, and tests candidates in the recorded order. See `ensemble/README.md` for the command and how to supply the WASI judge.

This research package records a rank-eight adapter on the exact 537,997,312-parameter round-04 Orrery checkpoint. It is experimental. Read `REPORT.md` and `RESULTS.json` before interpreting loss changes as coding improvements. The adapter is approximately 8.7 MB; the base weights are a separate 2.15 GB prerequisite and must match SHA256 `45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84`.

The exact parent is available in the [private base prerelease](https://github.com/Krilliac/Orrery-Coder/releases/tag/dense-538m-round04-base). Download its assets together and run `python restore_model.py` in that directory. Keep the restored parent there and point the inference worker's model path at it. All 28 remote asset sizes and SHA-256 digests were verified. `BASE_AVAILABILITY.json` records the published identity.

Install the repository's requirements in an environment with the appropriate CUDA or ROCm PyTorch build. These generation/training scripts currently select `cuda`; CUDA and ROCm PyTorch both use that device API. They are not a tested DirectML inference interface. Work from the repository root:

```powershell
$env:ORRERY_SOURCE_ROOT = $PWD.Path
$env:ORRERY_RUN_DIR = 'D:/my-orrery-inputs'
$env:PYTHONDONTWRITEBYTECODE = '1'
python experiments/repair06/verify.py
python experiments/repair06/experiment.py generate --source . --model D:/my-exact-round04-model --public experiments/repair06/eval/prepared-public.json --adapter experiments/repair06/adapter/repair-adapter.safetensors --out D:/fresh-runs/repair06-main
```

The native model directory must include the exact parent weights, configuration and tokenizer, whose original checksums are recorded separately. The adapter loader verifies its checksum and parent identity. To retrain into a new directory from the repository root:

```powershell
python experiments/repair06/experiment.py train --source . --model D:/my-exact-round04-model --train experiments/repair06/data/train.jsonl --dev experiments/repair06/data/dev.jsonl --out D:/fresh-runs/retrained-adapter
```

Training and adapter application use explicit `--source` and `--model` paths. `ORRERY_SOURCE_ROOT` and `ORRERY_RUN_DIR` are required by the WASI recipe/verification helpers; `ORRERY_MODEL` selects the independent second worker's native model. They are process environment settings, not automatic downloads. The fixed recipe and seed are in `PROTOCOL.md` and the script.

Create generation-only bundles before staging worker inputs. These explicit allowlists contain public histories and inference code, plus the optional adapter for the tuned main worker. They exclude training recipes, evaluation recipes and all private assertions:

```powershell
python experiments/repair06/worker_inputs.py --out D:/fresh-runs/main-inputs --adapter
python experiments/repair06/worker_inputs.py --out D:/fresh-runs/second-inputs
```

For two trusted workers, create a local JSON file with exactly `main` and `second` keys. Each value has an `argv` list and optional `cwd`. Commands should invoke the respective generator with separate output directories. A second-machine command may use an already configured trusted SSH identity and normal strict host verification; this helper provisions no remote system and embeds no host or key. Supply only commands you control. The main worker runs `experiment.py generate` and adds `--adapter`; the independent parent runs `second_worker.py` without an adapter. Then run:

```powershell
python experiments/repair06/workers.py --config D:/local-worker-config.json --out D:/fresh-runs/controller
```

For the measured AMD parent stream use the portable `second_worker.py`, preserving its automatic attention backend, greedy seed 57091, sampling seed 77091, per-answer likelihood measurement and exact model-file manifest. Set `ORRERY_MODEL` to its exact local model directory and select the intended GPU through the environment appropriate to that worker. Its command is `python second_worker.py --tag eval --public eval/prepared-public.json --out FRESH_OUTPUT`. It verifies all model files against `model-manifest.json` before loading their local custom model code. The main `experiment.py` keeps the measured NVIDIA cuDNN backend; use the separate AMD worker for the measured independent parent comparison.

The helper launches two separate processes concurrently with no shell interpolation. Controller overlap is recorded separately from GPU timing. Worker logs and local command configuration remain outside this archive. Creating a worker configuration does not establish SSH authorization or prove remote GPU concurrency.

The 203 training and 24 development pairs are original benign repair examples with whole-family development separation. There are 18 authored structural templates with related variants and 23 previously observed exact no-op responses. `data/fixtures.jsonl` contains the synthetic training recipes and verification assertions. To rebuild the dataset, copy only `data/build.py` and `data/recipe-fixtures.jsonl` into a fresh writable directory, preserve the environment variables, and run the copied build script. Archived output files use exclusive creation and should remain immutable. To replay all labels without replacing artifacts:

```powershell
python experiments/repair06/verify_data.py --out D:/fresh-runs/data-verification.json
```

These checks require the pinned WASI runtime at `$env:ORRERY_RUN_DIR/eval/wasm/runtime` and Wasmtime 51.0.0. Install it through the existing pinned public recipe with `python -m orrery.prepare_wasi --assets "$env:ORRERY_RUN_DIR/eval"` or provide its verified local archive through `--archive`. Candidate/reference code executes only in the existing capability-limited WASM judge. Original execution receipts and portable-copy hashes are distinct in `PACKAGE.json`; historical source hashes describe the original executed scripts.

The private research package includes the 30 public evaluation histories, sealed authored repair/control recipes, `eval/private.json` assertions and the public-only selector. **Keep the full evaluation directory on the scoring host; send workers only bundles produced by `worker_inputs.py`.** The checkpoint choice was fixed before held-out scoring. Verify all authored labels using `python experiments/repair06/verify_eval.py --out D:/fresh-runs/eval-verification.json`. To regenerate the suite, copy only `eval/build_suite.py`, `eval/repair_cases.json` and `eval/control_cases.json` into a fresh writable directory and run the copied builder with the environment settings above.

`eval/score.py select` accepts explicit `--main`, `--node`, optional `--parent`, and a fresh `--out`. The subsequent `eval/score.py grade --out SAME_OUTPUT` checks the sealed private assertions only after durable public selection. Raw model responses, hardware administration scripts, transcripts and credentials remain excluded from the published package.

Every packaged file is stored with Git `-text` attributes. Publication checks staged Git blobs, reopens their materialized files and verifies their SHA256 values, then checks committed blobs before pushing the new research branch. The final report lives at `experiments/repair06/REPORT.md`. The branch is based on `e0e3f1cd90f5178e36218ce8b9dbe71bc4e8364c`; canonical main remains unchanged.
