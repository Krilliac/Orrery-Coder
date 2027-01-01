# Orrery

Orrery is a research code base for small decoder-only language models for source code, built to train
on consumer 16 GB GPUs. The current work is **`zero-core-1b-gqa`**, a 968,973,331-parameter dense
transformer being pre-trained from random initialisation (the "Orrery-Zero" track). Earlier, smaller
checkpoints released from this repository are documented in
[Earlier released checkpoints](#earlier-released-checkpoints).

<img alt="Neural Cathedral rendering of zero-core-1b-gqa at Stage 2.5 8K (19.63B cumulative training tokens, s2278, RoPE theta=150,000): twenty storeys labelled L0 to L19 stacked around a bright central residual spine with glowing magenta V0 value-residual rails, twin bright L12/L14 collars around the L13 pivot, query-head spheres coloured by Energy weight norm, token-embedding cloud at the base, and final RMSNorm + tied LM head crown at the top." src="docs/media/cathedral_hero.jpg" width="880">

<sub>The model's 20 layers rendered from weight statistics in `Energy ‖W‖` at **19.63 B cumulative tokens**
(Stage 2.5 8K, `s2278`, `RoPE θ = 150,000`; archival Stage 1 2.44 B hero preserved at
[cathedral_hero_s1_2.44B.jpg](docs/media/cathedral_hero_s1_2.44B.jpg); Neural Cathedral, [docs/VIEWERS.md](docs/VIEWERS.md)).
Shapes and colours are weight statistics, not activations.</sub>

<img alt="Six key milestones of zero-core-1b-gqa side by side in the same Neural Cathedral pose from startup (0.12B archival) through 0.50B, 2.25B relay handoff, Stage 1 end (12.73B), Stage 2 4K winner (19.04B), and Stage 2.5 8K (19.63B)." src="docs/media/cathedral_milestones_hero.jpg" width="880">

<sub>Key milestones side by side from startup (`0.12 B*` archival) through Stage 1 (`0.50 B`, `2.25 B`, `12.73 B`),
Stage 2 4K (`19.04 B`), and Stage 2.5 8K (`19.63 B`). Panels `0.50 B → 19.63 B` share one `semantic_basis.npy`,
camera pose, and commit `a07b525` renderer (`*` marks archival pre-polish frames).</sub>

**Video tour (4 min):** [LLM Training in 3D | Inside Orrery 1B, Layer by Layer](https://www.youtube.com/watch?v=a34s9X4jV3A),
the Neural Cathedral stepping through the training checkpoints.

## Abstract

`zero-core-1b-gqa` is a 20-layer, 2,048-wide transformer with grouped-query attention (16 query /
4 key-value heads of dimension 128), QK-RMSNorm, rotary positions that restart at every document, an
intra-document attention mask, a ResFormer value residual and a SwiGLU MLP, with tied input/output
embeddings and a 32,768-token byte-level BPE vocabulary. Stage 1 pre-trains it on 5.05 B training tokens
(≈4.32 B distinct; small languages upsampled up to 4×) of source code in 25 languages toward a 15.0 B-token target, using Muon and AdamW, a warmup-stable-decay
schedule and FP8 matrix multiplications. The first 2.224 B tokens were trained on two local GPUs (one
NVIDIA, one AMD) with asynchronous DiLoCo; the run then continued on a rented cloud GPU under a
USD 49.80 cost cap. As of 2026-12-10 09:29 UTC the run had seen 2.73 B tokens; held-out loss on the local validation
slice fell from 4.92 to 0.725 bits per byte. The weights show no dead or frozen units; two slow trends
are under observation: narrowing query heads in layers 11-14 and negative value-residual weights in the
upper layers. This is a pre-training checkpoint: coding ability has not been measured for it.

## At a glance

| | |
|---|---|
| Model | `zero-core-1b-gqa`, dense decoder-only transformer, 968,973,331 parameters |
| Shape | 20 layers × width 2,048; GQA 16 Q / 4 KV heads, head dim 128; SwiGLU 5,632; tied embeddings |
| Distinctive components | QK-RMSNorm · RoPE θ = 10,000 with per-document reset · intra-document mask · value residual $v \leftarrow \lambda v + (1-\lambda) v_0$ |
| Tokenizer | `tok32k_ml_v2`: byte-level BPE, 32,768 tokens, 40 special tokens |
| Data | 5,049,792,350 training tokens of code (≈4.32 B distinct; small languages upsampled up to 4×), 25 languages, temperature-mixed ($\alpha$ = 0.5) |
| Stage 1 target | 15.0 B tokens (12.75 B before the learning-rate decay) at sequence length 2,048 |
| Optimisers | Muon (NorMuon, Turbo-4) on 901,775,360 matrix parameters; AdamW on 67,197,971 others |
| Precision | bf16 autocast · OCP FP8 matmuls · stochastic-rounding bf16 weights · fp32 optimiser state |
| Compute | 2 × 16 GB local GPUs (asynchronous DiLoCo), then 1 × RTX PRO 6000 96 GB via the HF Cloud Relay |
| Progress (2026-12-10 09:29 UTC) | 2,726,166,528 tokens (18.2 %); stable learning-rate phase; decay not started |
| Latest held-out val_bpb | 0.725 (local slice, 2.21 B tokens) · 0.733 (cloud slice, 2.80 B tokens): different slices, not comparable |
| Capability evaluations | none yet for this model |

Details: [architecture](docs/ARCHITECTURE.md) · [training and results](docs/TRAINING.md) ·
[viewers](docs/VIEWERS.md) · [glossary](docs/GLOSSARY.md) · [brain and model](docs/BRAIN.md) · [Stage 2 plan](docs/STAGE2_PLAN.md).

## Current status

**Snapshot: 2026-12-10.** The run is in progress; every number in this section will change. Sources
are the run's own logs; the charts are regenerated by
[`make_charts.py`](orrery-zero/ops/readme_media/make_charts.py).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/training_loss_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/media/training_loss_light.svg">
  <img alt="Training loss against tokens trained. The rolling median falls steeply in the first few hundred million tokens and then slowly, to about 1.3 nats per token by the 2.22 billion-token hand-off to the cloud relay; the cloud segment continues at a similar level, around 1.25." src="docs/media/training_loss_light.svg" width="880">
</picture>

Table view: [training_loss.csv](docs/media/training_loss.csv). Training loss is per-step cross-entropy
in nats per token; the local and cloud phases train on different data, so their levels are not
directly comparable.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/media/validation_bpb_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/media/validation_bpb_light.svg">
  <img alt="Held-out bits per byte against tokens trained, local slice in one colour and cloud slice in another. The local slice falls from 1.70 at 0.08 billion tokens to 0.725 at 2.21 billion with one outlier near 1.01; the cloud slice ranges between 0.70 and 0.94 from 2.28 to 2.80 billion tokens, with a spike to 0.836 at 2.75 billion and a latest value of 0.733." src="docs/media/validation_bpb_light.svg" width="880">
</picture>

Table view: [validation_bpb.csv](docs/media/validation_bpb.csv). val_bpb is validation cross-entropy
expressed in bits per UTF-8 byte (lower is better). The local and cloud runs score different held-out
slices (3.162 vs ≈ 3.071 bytes per token), so compare within one colour only. Single evaluations vary
by ±0.05-0.1.

| Measurement (as of 2026-12-10) | Value |
|---|---|
| Global tokens | 2,726,166,528 (local 2,224,160,768 to the hand-off + cloud 502,005,760) |
| Local val_bpb | 4.92 at step 0 → 1.696 at 0.08 B → 0.725 at 2.21 B tokens (hand-off evaluation) |
| Cloud val_bpb | 0.771 at 2.28 B → 0.699 at 2.59 B → 0.708 → 0.754 → 0.836 (spike) at 2.75 B → 0.733 at 2.80 B tokens |
| Cloud relay (09:29 UTC) | burst 2 of 4 running; ~50.5-50.9 k tokens/s at USD 2.75/h; an estimated USD 9.05 of the USD 49.80 cap spent (burst 1 billed plus a running estimate for burst 2) |
| Dead / frozen MLP neurons | 0 of 112,640 (weight-statistic heuristics) |

What the numbers do not say: there is no measurement yet of how well this checkpoint writes correct
code. A 12-prompt suite on the 2.224 B-token hand-off export produced well-formatted code in the
prompt's language, but every algorithmic completion was wrong, 6 of the 10 greedy completions fell into
repetition, and the one English prompt was continued as JavaScript
([TRAINING.md §9](docs/TRAINING.md#9-qualitative-sample-behaviour);
transcript [prompt_suite_2.25B.json](docs/media/prompt_suite_2.25B.json)).

### How the weights evolve (0.12 B → 19.63 B cumulative tokens)

All twelve milestones from initial training through Stage 1 (`0.12 B* → 12.73 B`, 2K ctx, $\theta = 10\text{k}$),
Stage 2 4K (`16.34 B → 19.04 B`, $\theta = 50\text{k}$), and Stage 2.5 8K (`19.63 B`, $\theta = 150\text{k}$),
in one fixed camera pose and shared `semantic_basis.npy` (`*` marks archival pre-polish frames from `0.12 B` and `1.49 B`):

<img alt="Twelve-panel (2x6) Neural Cathedral Energy weight-norm progression of zero-core-1b-gqa from 0.12B startup through 0.50B, 1.00B, 1.49B, 2.25B, 9.00B, 12.01B, 12.73B Stage 1 end, 16.34B Stage 2 mid, 18.26B Stage 2 pre-decay, 19.04B Stage 2 winner, and 19.63B Stage 2.5 8K." src="docs/media/cathedral_lifetime_energy.jpg" width="880">

<sub>**Energy `‖W‖` across the full lifetime (`0.12 B* → 19.63 B`).** Watch the `L12`/`L14` norm collars frame the `L13` pivot and the upper `V₀` value-residual taps (`L13`, `L15–L19`) grow from hairline pink at `0.50 B` (`1 − λ ≈ 1.0–1.57`) to bright gold-white at `19.63 B` (`1 − λ` peaking at `4.24` on `L18`).</sub>

<img alt="Twelve-panel (2x6) Neural Cathedral Plasticity ΔW progression of zero-core-1b-gqa from 0.12B startup through 19.63B Stage 2.5 8K, showing relative weight velocity between consecutive checkpoints." src="docs/media/cathedral_lifetime_plasticity.jpg" width="880">

<sub>**Plasticity `ΔW` across the full lifetime (`0.12 B* → 19.63 B`).** Each frame's colour scale fits that frame; `0.12 B*` and `0.50 B` have no prior baseline and show the energy-deviation proxy. Earlier dense Stage 1 `0.12 B → 2.46 B` strips remain at [evolution_plasticity.jpg](docs/media/evolution_plasticity.jpg) and [evolution_energy.jpg](docs/media/evolution_energy.jpg).</sub>

<details>
<summary><b>More comparisons:</b> Top-down mandala (<code>0.50 B → 19.63 B</code>), L13 pivot close-ups, and renderer commit diff (<code>cb6950d</code> vs <code>a07b525</code>)</summary>

<img alt="Ten-panel top-down Neural Cathedral mandala view from 0.50B through 19.63B in Energy weight norm." src="docs/media/evolution_phases_top.jpg" width="880">

<sub>Top-down mandala (`Energy ‖W‖`, `0.50 B → 19.63 B`).</sub>

<img alt="Ten-panel L13 pivot storey close-up from 0.50B through 19.63B showing head differentiation, 64-ring RoPE band, and strengthening V0 magenta rails and taps." src="docs/media/evolution_phases_L13.jpg" width="880">

<sub>`L13` pivot close-up (`Energy ‖W‖`, `0.50 B → 19.63 B`).</sub>

<img alt="Side-by-side 2x2 comparison of the Neural Cathedral renderer before (commit cb6950d) and after (commit a07b525) in Overview and L13 close-up views on Stage 2 winner s17050." src="docs/media/cathedral_commit_compare.jpg" width="880">

<sub>Renderer commit comparison on identical `Stage 2 winner (s17050)` weights: commit `cb6950d` (left) vs commit `a07b525` (right — single-snapshot `Energy ‖W‖` default, unobstructed top caption, magenta `TubeGeometry` `V₀` rails, adaptive tap scaling, dynamic `RoPE θ=50,000` labels, and `0` console errors).</sub>

</details>

Two slow trends are visible in the weight statistics
([TRAINING.md §8](docs/TRAINING.md#8-weight-space-findings)):

- **Query heads narrowing in L11-L14.** The mean effective rank of L13's query heads fell from 110.3
  (0.12 B tokens) to 58.0 of 128 at the latest snapshot; the narrowest head is L13 head 15 at 43.7. Whether this
  reflects positional or "attention-sink" behaviour cannot be decided from weights alone.
- **Negative value-residual weights in upper layers.** $\lambda$ started at 0.5 everywhere; L13 and
  L15-L19 are now at about −0.83 to −1.76, i.e. they add 1.8-2.8 × layer 0's values and subtract part of
  their own. The growth is flattening and the loss keeps improving.

### Viewers

<table>
<tr>
<td width="50%"><img alt="Command Center: Stage 1 token-budget bar at 2.825 B of 15.00 B tokens with relay markers, KPI cards for cloud throughput, step, val_bpb, train loss, disk and last update, the loss and val_bpb chart, and the training-control deck." src="docs/media/command_center_top.jpg"></td>
<td width="50%"><img alt="Neural Cathedral with panels: the 3-D stack in the centre, lenses and anatomy toggles on the left, global statistics including a value-residual bar chart and the strongest head circuits on the right, and a 29-snapshot timeline at the bottom." src="docs/media/cathedral_ui_overview.jpg"></td>
</tr>
<tr>
<td><b>Command Center</b> (<code>:8788</code>): progress, throughput, cloud cost, model specification, CPU playground.</td>
<td><b>Neural Cathedral</b> (<code>:8789</code>): weight statistics of every extracted checkpoint in 3-D, with a timeline.</td>
</tr>
</table>

Both are local-only web apps (bound to 127.0.0.1) that run on the CPU. Launch commands, panel
descriptions and the exact definitions of every statistic are in [docs/VIEWERS.md](docs/VIEWERS.md).

## In plain words

| Term | Meaning here |
|---|---|
| Language model | A program that predicts the next piece of text. This one is learning to predict source code. |
| Parameters | The ~969 million adjustable numbers the model learns. |
| Tokens | The pieces text is cut into; on this code, one token covers about 3.2 characters on average. |
| Pre-training | The first, longest phase: reading billions of tokens and learning to predict each next one. Following instructions is taught later. |
| Layers | 20 stacked processing stages. Each one looks back at earlier text (attention) and then refines each token (MLP). |
| Loss / bits per byte | How surprised the model is by unseen code. Lower is better; 0.725 bits per byte means the model could compress unseen code to about 9 % of its 8-bit size. |
| DiLoCo | Two home GPUs train copies of the model and merge what they learned every 50 steps. |
| HF Cloud Relay | A rented cloud GPU that continues the same training in shifts of under six hours, with a hard spending limit. |
| Weight statistics | Measurements of the stored numbers (their size and how much they change), not of the model's behaviour. |

The [glossary](docs/GLOSSARY.md) explains every term used in the documentation and includes a word map
of how the concepts relate.

## Repository map

| Path | Contents | Status |
|---|---|---|
| [`orrery/`](orrery/README.md) | Core package: model (`modeling_orrery.py`, `configuration_orrery.py`), trainer (`train_lm.py`), optimisers (`muon.py`, `optim_extras.py`, `sparseloco.py` for DiLoCo), data pipeline, `bpb.py`, GGUF/HF exporters, low-precision training, tool/coder agents, evaluations; tests in `orrery/tests/` | current |
| [`orrery-zero/`](orrery-zero/PHASE1-RESULTS.md) | The from-scratch track: [`ops/`](orrery-zero/ops/README.md) (viewers, exporter, relay tools), [`hf_cloud/`](orrery-zero/hf_cloud/SETUP.md) (HF Jobs trainer and launcher), `factory/` (corpus builders, decontamination audits, tokenizer tools), `ladder/` (ablation runner), `eval/` (evaluation harnesses, quantisation gate), [`tooluse/`](orrery-zero/tooluse/README.md), [`exec_isolation/`](orrery-zero/exec_isolation/README.md) | current |
| [`docs/`](docs/) | This documentation, the [speed-up and HF playbook](docs/SPEEDUP-AND-HF-PLAYBOOK.md), [update-aware reasoning](docs/UPDATE-AWARE-REASONING.md), media, and [`research/`](docs/research/README.md) | current; `research/` is historical |
| `checkpoints/` | Configs, tokenizers and weight manifests of the earlier released checkpoints | historical releases |
| `orrery-round11/`, `orrery-round12/`, `orrery-round13/` | Only the frozen evaluation data, decontamination helpers and ablation baseline that the live decontamination and ablation code reads (the round-11 evaluator scripts were removed) | data for live tooling |
| `chat.py`, `fetch_weights.py` | Chat CLI and release downloader for the earlier checkpoints | current for those checkpoints |
| `tests/` | Root tests for the downloader and `trust_remote_code` opt-in | current |
| [`notices/`](notices/) | Third-party licences and attributions | current |

Run directories (checkpoints, logs, snapshots, launch scripts of the live run) are kept outside the
repository; the tools take them as `--run-dir` or `$ORRERY_RUN_DIR`.

### Environment variables

| Variable | Meaning |
|---|---|
| `ORRERY_RUN_DIR` | Live run directory (checkpoints, logs, snapshots) |
| `ORRERY_REPO_ROOT` | Repository root, when a tool is run from outside the checkout |
| `ORRERY_WORK_ROOT` | External workspace that holds corpora, `runs/` and historical exclusion manifests (must exist; no silent fallback) |
| `ORRERY_EVAL_SCRATCH_ROOT` | Directory holding the `eval/` and `data/` trees of the coder scratch workspace (WASI runtime, public benchmark exports). Defaults to `~/orrery-scratch`; decontaminator tests skip when the required eval files are missing |
| `ORRERY_WASI_RUNTIME` | WASI Python runtime directory (default `$ORRERY_EVAL_SCRATCH_ROOT/eval/wasm/runtime`) |
| `ORRERY_REAL_TOKENIZER_JSON` | Optional real `tok32k_v1` tokenizer for one GGUF export test |
| `ORRERY_NODE1_WORK_DIR`, `ORRERY_NODE1_PYTHON` | Node1 workspace and Python used by `orrery-zero/node1/run_node1_zero_ablation.py` |

See also [`orrery-zero/ops/README.md`](orrery-zero/ops/README.md) for the ops variables.

## Working with the source

From a clone, install `requirements-training.txt` to prepare data and train, or `requirements-test.txt`
for the test suite. CUDA-specific features need the matching PyTorch build for your hardware; Flash
Linear Attention, TorchAO and DirectML are optional backends with their own platform requirements.

```console
python -m orrery.train_lm --help
python -m orrery.posttrain_code --help
python -m pytest -q -m fast
```

## Tests

`pytest.ini` collects `orrery/tests`, `orrery-zero` (data factory, import and decontamination, evaluation,
ladder, sizing, tool use) and `tests`; plain `python -m pytest` runs all of them. `conftest.py`
assigns every test one tier marker, so no test file carries it by hand:

| Tier | Marker | Contents | Run when | Command |
|---|---|---|---|---|
| Fast | `fast` | Pure-Python manifests, flags, metrics, data tooling; builds no model, but needs CPU torch installed (many modules import it through transformers) | Every pull request (CI) | `python -m pytest -m "fast and not load_sensitive"` |
| CPU model | `cpu_model` | Tiny model, masking, cache, export schema and round-trip, resume (modules that import torch) | Every pull request (CI) | `python -m pytest -m "cpu_model and not load_sensitive"` |
| Backend | `backend` | CUDA, ROCm and DirectML kernels and precision paths; skips on CPU with the reason | Changes that touch supported devices, on a GPU host | `python -m pytest -m backend` |
| Release | `release` | llama.cpp native parity, real quantize/server runs, isolation VMs, real tokenizers, real data and eval files, populated data caches | Certified model releases | `python -m pytest -m release --require-release-no-skips` |

Viewer tests: `for f in orrery/tests/js/*.test.mjs; do node --test "$f"; done` (needs `node`).

* Set `CUDA_VISIBLE_DEVICES=-1` and `HIP_VISIBLE_DEVICES=-1` to keep the tests off the GPUs. Leave
  `ORRERY_EVAL_SCRATCH_ROOT` and `ORRERY_WORK_ROOT` unset for the fast tier: a clean clone passes without them.
* Every skip prints its reason (`-rs`), including the missing binary or environment variable
  (`ORRERY_LLAMA_PARITY_BIN`, `ORRERY_LLAMA_BIN_DIR`, `ORRERY_WSB_E2E`, `ORRERY_WSL_E2E`, `ORRERY_NET_TESTS`).
  `--require-release-no-skips` fails a release run if any release-tier test skipped (a skip at collection counts too), so it
  cannot pass on skips alone. The only exempt skips are either/or branches of one test that always skip on one side
  (`_STRUCTURAL_SKIP` in `conftest.py`).
* Known failures are `xfail(strict=False)` with a reason in `conftest.py` (`KNOWN_FAILURES`) and show in the `-rx` summary.
  `KNOWN_CI_RUNNER_FAILURES` does the same only on GitHub's hosted Windows runner, for failures no developer host shows.
  `load_sensitive` marks tests whose result depends on host load (two concurrency tests in `test_zerogpu_bench.py`, the
  wall-clock deadline test in `test_hf_pro_stream.py`, and commit-heavy tests); run them with `-m load_sensitive`.
* CI (`.github/workflows/tests.yml`) first collects the whole suite, then runs the fast tier in five path shards and the
  cpu_model tier in three on Ubuntu and Windows, plus the viewer tests, with CPU torch and `requirements-ci.txt`, a subset that omits Triton,
  Flash Linear Attention and TorchAO. Commit-heavy tests are `load_sensitive` and stay out of the fast tier.
* `orrery-round11/12/13`, `checkpoints/`, `docs/` and `notices/` hold no active tests and are excluded from
  collection (`norecursedirs` in `pytest.ini`).

## Documentation

| Document | Scope |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | `zero-core-1b-gqa`: diagrams, equations, parameter count, what is absent |
| [docs/TRAINING.md](docs/TRAINING.md) | Stage 1 recipe, DiLoCo, HF Cloud Relay, evaluation method, results, weight-space findings, plan |
| [docs/AMD-VULKAN-INFERENCE.md](docs/AMD-VULKAN-INFERENCE.md) | Opt-in Linux RX 9060 XT generation with a value-residual-aware Vulkan runtime |
| [docs/VIEWERS.md](docs/VIEWERS.md) | Command Center, Neural Cathedral, relay_watch, regenerating the media |
| [docs/GLOSSARY.md](docs/GLOSSARY.md) | Plain-language word map of all terms |
| [docs/SPEEDUP-AND-HF-PLAYBOOK.md](docs/SPEEDUP-AND-HF-PLAYBOOK.md) | Measured throughput ladder and copy-paste recipes (single GPU, AMD, DiLoCo, ZeroGPU, HF Jobs) |
| [orrery/README.md](orrery/README.md) | The wider `Orrery` model family, presets and trainer flags |
| [orrery/CODING.md](orrery/CODING.md) | Coding chat, tool sessions, post-training and evaluation commands |
| [orrery/docs/RUNTIME-FORMAT.md](orrery/docs/RUNTIME-FORMAT.md) | Chat and special-token format |
| [orrery-zero/ops/README.md](orrery-zero/ops/README.md) | Ops tools and their environment variables |
| [orrery-zero/hf_cloud/SETUP.md](orrery-zero/hf_cloud/SETUP.md) | HF Jobs setup, preflight and calibration |
| [orrery-zero/PHASE1-RESULTS.md](orrery-zero/PHASE1-RESULTS.md) | Orrery-Zero phase 1 results (generated from receipts) |
| [orrery-zero/train/RECIPE-1B-SINGLE-GPU.md](orrery-zero/train/RECIPE-1B-SINGLE-GPU.md) | Single-GPU fallback recipe (historical; predates the live recipe) |
| [docs/UPDATE-AWARE-REASONING.md](docs/UPDATE-AWARE-REASONING.md) | Experimental update-aware delta cell |
| [docs/research/](docs/research/README.md) | Research notes: historical snapshot predating `zero-core-1b-gqa` |
| [EVALUATION.md](EVALUATION.md), [HARDWARE.md](HARDWARE.md), [PRECISION.md](PRECISION.md), [DATA_SOURCES.md](DATA_SOURCES.md) | Earlier released checkpoints: evaluations, resource use, INT4 inference, data sources |
| [FOUNDATION_PROVENANCE.md](FOUNDATION_PROVENANCE.md) | Data provenance of the foundation / 3B-family track |
| Project history | Earlier experimental rounds were removed from the tree; they remain in git history up to and including commit `8057802` |

---

## Earlier released checkpoints

This section describes three checkpoints published earlier as GitHub Release assets. They are
separate from `zero-core-1b-gqa` and use a different tokenizer, data lineage and architecture.

**Project history.** Earlier experimental rounds (the Round 11 to 13 dense-1B reports and
Orrery-Delta / Orrery-v3 experiments, repair and training rounds, and release manifests) were
removed from the tree. They remain in git history up to and including commit `8057802`.

The released checkpoints are small, experimental native PyTorch coding checkpoints, published for
reproducible inference and further research. They generate code and structured tool actions, but their
measured coding and autonomous-debugging success is limited.

### Checkpoints

| Download name | Architecture | Total parameters | Local directory | Release tag |
| --- | --- | ---: | --- | --- |
| `dense-214m` | Dense transformer | 213,953,536 | `checkpoints/dense-214m` | `dense-214m-v1` |
| `moe-1b` | Shared expert plus top-2 of 5 routed experts per block | 1,142,031,361 | `checkpoints/moe-1b` | `moe-1b-v1` |
| `moe-3b` | Shared expert plus top-2 of 5 per block | 3,056,315,393 | `checkpoints/moe-3b` | `moe-3b-v1` |

These released checkpoints use the original 32,768-token tokenizer of that lineage and a 2,048-token
context window. The 1.142B MoE has 16 blocks and approximately 491.9M nominal active parameters per
token. That is parameter accounting, not a measured memory or FLOP requirement: all stored weights
still need storage. Its 234.9M-parameter host lookup table remained frozen, with an untrained value
projection, in this release.

Among these released checkpoints, the 214M dense checkpoint is the default download. The held-out
comparison covers the released models and three new candidates. The trained 3.056B MoE passed 8 of 88
Python functions and completed 0 of 10 fresh debugging workspaces.
[Evaluation and selection results](EVALUATION.md) · [3B model card](checkpoints/moe-3b/MODEL_CARD.md)

### Download

Use a Python 3.12 environment and install the repository dependencies:

```console
python -m pip install -r requirements.txt
```

Install GitHub CLI and sign in with `gh auth login` (the downloader drives
`gh release download`), then:

```console
python fetch_weights.py dense-214m
python fetch_weights.py moe-1b
python fetch_weights.py moe-3b
```

The checkpoints are self-contained Hugging Face directories after download.
Weight bytes are GitHub Release assets rather than ordinary Git objects. The
tracked manifests
[dense weights.json](checkpoints/dense-214m/weights.json),
[MoE weights.json](checkpoints/moe-1b/weights.json) and
[3B MoE weights.json](checkpoints/moe-3b/weights.json) record the repository, release
tag, asset filenames, and SHA-256 hashes. Each release tag targets the repository
commit containing its manifest and checkpoint configuration; the asset bytes are
pinned separately by their checksums. Use the manifests from that release
checkout; the downloader verifies the recorded bytes. Release assets are listed
on this repository's Releases page under the tags above. Authentication
uses the installed GitHub CLI's current account; credentials do not belong in
notebooks or committed configuration.

### Generate locally

For a single prompt on a CUDA GPU, load the checkpoint in BF16 to reduce
weight storage. The MoE keeps its lookup table in system RAM.

```console
python chat.py moe-1b --device cuda --dtype bf16 --prompt "Write a Python function that adds two integers."
```

Omit `--prompt` for interactive chat. The default precision follows the
checkpoint. A BF16 load leaves the original download intact.

The released 1.142B MoE also supports mixed INT4 inference on a compatible CUDA
GPU. Install the optional TorchAO package alongside the tested PyTorch version.

```console
python -m pip install torchao==0.18.0
python chat.py moe-1b --device cuda --dtype int4 --prompt "Write a Python function that adds two integers."
```

This packs attention and feed-forward projections at load time. It keeps the CPU
lookup table, embeddings and routers in BF16. The checkpoint on disk stays at
its original precision. See the [matched memory measurements](PRECISION.md).

This CPU BF16 example uses only the downloaded directory. Replace the directory
with `checkpoints/moe-1b` to load the sparse checkpoint. Framework/runtime buffers
need memory beyond the parameter storage, and CPU generation can be slow.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

directory = "checkpoints/dense-214m"
tokenizer = AutoTokenizer.from_pretrained(
    directory, local_files_only=True, trust_remote_code=True
)
model = AutoModelForCausalLM.from_pretrained(
    directory,
    local_files_only=True,
    trust_remote_code=True,
    dtype=torch.bfloat16,
).eval()

messages = [{
    "role": "user",
    "content": "Write a Python function that adds two integers."
}]
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False)
with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=128,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=[
            tokenizer.eos_token_id,
            tokenizer.convert_tokens_to_ids("<|im_end|>"),
        ],
    )
print(tokenizer.decode(
    output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True
))
```

The custom architecture is supplied with the checkpoint;
`trust_remote_code=True` lets Transformers load that packaged implementation.
Keep the native chat template and tokenizer. The context limit includes both
the prompt and generated tokens. Loading these weights generates text; executing
tool actions requires a separately configured host harness. Review generated
code and use isolated execution before relying on it.

Both packaged exports previously passed local-only standard Hugging Face CPU
reload checks: tied embeddings, matching vocabulary, saved chat template, finite
BF16 logits, and short greedy generation. Those are package-operability checks,
not coding-quality measurements.

### Earlier independent measurements

These measurements belong to the exact earlier released checkpoints named above; none of them applies
to `zero-core-1b-gqa`.
Each coding task received one greedy completion with a 256-new-token limit,
without retrieval or tool assistance. These are small sampled/restricted suites,
not full benchmark leaderboard results.

| Checkpoint | Original Python tasks | Sampled MBPP | Python repairs | Restricted C++ | Restricted C# |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense 214M | 0/20 | 4/60 | 0/12 | 0/8 | 0/8 |
| MoE 1.142B | 0/20 | 2/60 | 0/12 | 0/8 | 0/8 |

The original Python tasks used a bounded interpreter. MBPP and repair candidates
ran in CPython/WASI. C++/C# scoring used a restricted parser/interpreter rather
than native compiler coverage. In a separate independent workspace evaluation
with a 12-action limit, **both checkpoints completed 0/10 verified tasks**. No
confidence forecasts were emitted in that evaluation, so Brier scores were
undefined. Autonomous repository repair remains experimental.

The earlier 48-pair reliability preference exercise favored the authored preferred
response on 48/48 pairs for both checkpoints **and the original base model**.
It detected no improvement from post-training and does not establish reliable
spontaneous confidence or debugging behavior. A separate dense debugging trial
with one visible assertion and up to three attempts passed 0/20 tasks on the
remaining unseen checks.

### Training provenance and limitations

The lineage of these released checkpoints includes FineWeb-Edu base pretraining, BigCode coding
material, selected public library implementation files, Magicoder multilingual instruction
examples, and original synthetic/executed tool and reliability examples. Recorded
pretraining progress reached 256,278,528 tokens before the subsequent supervised
and tool-adaptation stages. The sparse release added 360 routed adaptation
updates; a larger stored parameter count alone does not show a quality gain.
See [DATA_SOURCES.md](DATA_SOURCES.md) for pinned sources and attribution. (The
`zero-core-1b-gqa` corpus is described in [docs/TRAINING.md](docs/TRAINING.md#1-data-and-tokenizer).)

The checkpoints can produce incorrect code, invalid tool actions, unsupported
claims, and inconsistent instructions. Training filters and exact overlap checks
do not prove complete semantic benchmark decontamination. Python received the
strongest execution-based checks; wider language, framework, long-context, and
production-workload coverage remains unmeasured. There is no guarantee of
correctness, safe execution, calibrated confidence, or task completion.

Measured CPU and GPU resource use is documented in [HARDWARE.md](HARDWARE.md). The larger-model
foundation track has separate [data provenance](FOUNDATION_PROVENANCE.md). See the separate
[3B model card](checkpoints/moe-3b/MODEL_CARD.md) for its training and release scope.

## License

The repository [MIT license](LICENSE) covers the implementation and the released
model weights, including `krill156/orrery-zero-1b-gqa` and all Orrery checkpoints.
Third-party materials retain their own notices and terms in [notices/](notices/).
Training data remains under the licences of its upstream sources; consult the
verified source records and applicable upstream terms. Generated programs are
model outputs and keep the terms that apply to those outputs.
