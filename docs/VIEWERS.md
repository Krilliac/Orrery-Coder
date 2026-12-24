# Viewers and monitoring tools

Three read-mostly tools observe the Stage 1 run of `zero-core-1b-gqa`:

| Tool | Path | Port | What it shows |
|---|---|---|---|
| **Command Center** | `orrery-zero/ops/dashboard/` | 8788 | training telemetry, cloud relay status, model specification, CPU playground, exports |
| **Neural Cathedral** (3D Live Neural Map) | `orrery-zero/ops/neural_map/` | 8789 | a 3-D rendering of statistics computed from the checkpoint weights, over training time |
| **relay_watch** | `orrery-zero/ops/relay_watch.py` | none (console) | one line per notable event in the cloud relay or local run |

All three run on the CPU, bind to the loopback interface only, and read from a run directory
(`--run-dir`, default `$ORRERY_RUN_DIR`). A one-paragraph overview of every ops tool and its
environment variables is in [orrery-zero/ops/README.md](../orrery-zero/ops/README.md). The launch
scripts used for the live deployment (`start_dashboard.ps1`, `launch_neural_map.ps1`) are copies kept in
the run directory, not in the repository; whether those copies match the repository versions has not
been checked.

The Neural Cathedral front end (`neural_map/index.html`) is under active development; this document
describes the version on the current branch.

A 4-minute video tour of the Neural Cathedral across the training checkpoints:
[LLM Training in 3D | Inside Orrery 1B, Layer by Layer](https://www.youtube.com/watch?v=a34s9X4jV3A).

---

## 1. Command Center (`:8788`)

<img alt="Command Center top of page: header with HF cloud spend, a Stage 1 token-budget bar at 2.825 B of 15.00 B tokens with relay hand-off and relay-target markers, six KPI cards (cloud speed, global step, held-out val_bpb, train loss, disk and commit memory, last update), the loss and val_bpb chart, and the training-control side deck." src="media/command_center_top.jpg" width="880">

### 1.1 Launch

```console
CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 \
python orrery-zero/ops/dashboard/server.py --port 8788 --run-dir "$ORRERY_RUN_DIR"
```

The server prints `ORRERY_DASHBOARD_READY http://127.0.0.1:<port> (run_dir=...)`. `--port` defaults to
8788 and `--run-dir` to `$ORRERY_RUN_DIR`, else `./orrery_run` (`main` in `server.py`). Optional
environment: `ORRERY_REPO_ROOT`, `ORRERY_TOK_DIR`, `ORRERY_PYTHON`, `ORRERY_HF_REPO`,
`ORRERY_NODE1_SSH_HOST`, `ORRERY_NODE1_WORK_DIR`, `ORRERY_STAGE2_SCRIPT`, `ORRERY_TOTAL_TOKENS`
(default 15e9, `DEFAULT_TOTAL_TOKENS`), `ORRERY_SONDER_INFER_BIN` (module constants of `server.py`).

### 1.2 Security model

- The HTTP server binds `127.0.0.1` only (`ThreadingHTTPServer(("127.0.0.1", port), ...)` in
  `main`).
- Every request is host-checked (Host must be `127.0.0.1` or `localhost`).
- Every POST additionally needs a loopback `Origin` (if present) and the header `X-Orrery-Token`, whose
  value must equal a random per-process token (`secrets.token_hex(24)`, compared with
  `compare_digest`; `CommandCenterState.__init__` and `_check_post_security` in `make_handler`). The page receives the token when it is served
  (placeholder `__ORRERY_CSRF_TOKEN__` in `static/index.html`); after a 403 the front end re-fetches the
  page token (`refreshCsrfToken()` in `static/app.js`).
- Log tails and API responses pass through a secret scrubber (`scrub_secrets` in `hf_cloud_bridge.py`).
- Only allow-listed actions exist; there is no arbitrary command execution (module docstring of
  `server.py`).

### 1.3 Panels

| Panel | Content |
|---|---|
| Header | model name and size, HF cloud state and spend against cap, GGUF/playground readiness, links to the Neural Cathedral, auto-poll pause and refresh |
| Stage 1 token budget | global tokens against 15.0 B, milestone ticks at 0.5, 1, 2.5, 5, 7.5, 10, 12.75 (pre-decay) and 15 B (`STAGE_MILESTONES_B`), relay hand-off and relay-target markers, ETAs to the next milestone, to 12.75 B and to 15 B |
| KPI cards | throughput (cloud tokens/s and tokens per dollar in cloud mode), global step, latest held-out val_bpb, train loss, disk and memory commit, time of last update |
| Loss & held-out val_bpb curve | local loss (blue), HF cloud loss (gold), val_bpb on a right axis (green), relay hand-off marker; ranges *Full*, *Relay*, *Recent*; optional EMA and log scale |
| Throughput | committed tokens/s per DiLoCo sync round; in cloud mode, the cloud GPU speed with session average, median and the local 2-GPU baseline |
| Dual-GPU nodes & training control | the HF Cloud card (below) and one card per local GPU (utilisation, clock, VRAM, temperature, power; *Start/Resume*, *Restart*, *Stop*) |
| Model architecture | specification, parameter budget and the recipe recorded in the newest HF checkpoint |
| Tabs | *Live Output & Logs*, *Model Playground* (CPU), *Checkpoints / Exports & Private HF*, *Background Jobs* |

When the cloud relay is active and the local coordinator is not running, `/api/status` reports
`mode = "hf_cloud"` and merges cloud tokens, loss, evaluations and series into the same fields
(`merge_cloud_into_metrics` in `server.py`).

#### Idle cost

The page usually sits open next to the training job on the same GPU, so nothing on it animates
without end. The charts redraw only when their data or size changes. The two rings around the
status dot stand still and **step once for each answered `/api/status` poll** (every 3 s): rings that
keep stepping mean the page is receiving data, rings that stopped mean it is not (the *link lost*
badge says the same). The dashes on the model diagram's data-flow line are still, and travel for two
passes when the diagram is pointed at. With `prefers-reduced-motion` the rings do not step and the
dashes do not travel.

#### Freshness: a poll is not progress

The bridge keeps five clocks apart. All are UTC ISO-8601 strings in `cloud_relay` of `/api/status`
(and in `cloud_status.json`); any of them can be `null`.

| Field | Meaning | Moves when |
|---|---|---|
| `last_poll_at` | last attempt to ask the HF backend (`polled_utc` is the same value, kept for older readers) | every poll, also a failed one |
| `last_backend_success_at` | last time the backend answered | a poll succeeds; a poll that fell back to the cached log does not count |
| `last_step_advanced_at`, `progress_step` | last observed increase of the job's step, and that step | the newest step in a real backend answer is higher than any seen before for this job |
| `last_checkpoint_uploaded_at`, `last_checkpoint_step` | time and cloud step of the newest remote `latest.json` pointer | the pointer names a new step (its own `updated_utc` is used when it has one) |
| `last_eval_at`, `last_eval_step` | when the newest eval was first seen, and its step | a new eval line appears |

`progress_status` is computed from these when the status is read (`compute_progress_status`), so a
status file left by an earlier session cannot look live:

| `progress_status` | Condition |
|---|---|
| `running` | the job reports a live stage and its step advanced within `progress_stale_after_s` (300 s; `progress_stale_seconds` in `active_relay.json` overrides it) |
| `stale` | the job reports a live stage, but no step advance was observed for longer than that |
| `stopped` | the last backend answer gave a terminal stage (`COMPLETED`, `ERROR`, `CANCELED`, ...) |
| `unknown` | no job is connected, the backend has not answered for `backend_stale_after_s` (120 s; `backend_stale_seconds` overrides it), or a live job has not shown its first step yet |

Basis for the 300 s limit: in the cloud log of this run the median gap between consecutive step lines is
5.1 s and the largest, at eval steps, is 21 s (measured 2026-12-10), so a healthy job never comes near it.
A step counts as first seen per job: when a relaunched job replays steps an earlier job already logged,
they are stamped with the time the new job logged them.

`progress_status_reason` says which rule applied, `progress_age_s` and `backend_age_s` are the two ages
in seconds, and `backend_ok` is false as soon as the latest poll failed (`api_error` holds the error).

In cloud mode `metrics.last_train_utc` is `last_step_advanced_at`, never the poll time, and
`metrics.throughput_sample_utc` is the time of the step the throughput figure comes from. The ETAs are extrapolated only
while `progress_status` is `running`; otherwise `eta_next_stage_h`, `eta_pre_decay_h` and `eta_15b_h`
are `null`, `metrics.eta_suspended` is true and `metrics.eta_suspended_reason` repeats the reason. A
pinned view of a finished job keeps its tokens, step and curves: only the claims about the present
are withdrawn.

On the page: the line under *Last Update* reads "Step advanced 20s ago", "No new step · 12m ago",
"Job stopped · last step ..." or "HF backend failing · last OK 3m ago", and its tooltip lists all five
clocks; the HF Cloud pill gains "· STALE" or "· NO BACKEND"; the ETA chips read "paused" with the
reason in their tooltip; a throughput figure that is not from a running job carries "· sample 12m ago".
The local 2-GPU mode is unchanged (its `last_train_utc` is the trainer's own record time). The Neural
Cathedral HUD appends "· stale", "· stopped" or "· no backend" to its step / speed cell in cloud mode.

<img alt="Loss and held-out val_bpb chart in Relay range: a short blue local-loss segment before a dashed hand-off line at 2.224 B tokens and step 12,600, eleven green cloud val_bpb points on the right axis between about 0.70 and 0.94, and the gold cloud training loss with its EMA around 1.25 to 1.35 at the right." src="media/command_center_loss_chart.jpg" width="880">

The step axis of this chart is the dashboard's step label ($12{,}600 + \text{cloud step}$ after the
hand-off). A cloud step holds 262,144 tokens. The initial local run used 131,072 per main step, and
the later local continuation uses 262,144 ([TRAINING.md §3.2](TRAINING.md#32-batch-size)).
The local estimate adds main steps since the last sync at that sync’s measured tokens per main step.
The committed counter includes only accepted work at completed syncs. After a restart the readouts
show a dash until a count is available. A dash in the peer-loss readout means the log cannot
establish a count for this run.
Local and cloud val_bpb use different validation slices and are not comparable.

<img alt="HF cloud GPU speed chart: warm tokens per second over about 2,290 burst steps, flat near 50 k with six brief dips marked in red, a dashed median at 50.9 k and a dashed local 2-GPU baseline at 15 k labelled cloud times 3.4." src="media/command_center_throughput.jpg" width="880">

The "local 2-GPU baseline" line in this chart is drawn from the dashboard's own baseline value; the
planned local net rate in the launcher header is ~19.3-19.8 k tokens/s ([TRAINING.md §4](TRAINING.md#4-local-phase-two-gpu-asynchronous-diloco)).

#### HF Cloud card

<img alt="HF Cloud card for the rtx-pro-6000 flavour, state RUNNING: about 50.8 k tokens per second and 66.5 M tokens per dollar, plus 600.57 M tokens in burst 2 at 190 of 348 minutes, an estimated 10.55 of 49.80 dollars spent (39.25 left), budget and burst-clock bars, and buttons Connect, Auto-Detect, Open HF Job, Refresh HF Now, Sync HF to 3D Map and Local View." src="media/command_center_hf_cloud_card.jpg" width="422">

The card is fed by `hf_cloud_bridge.py`, which polls the job read-only (`HfApi`) and writes
`cloud_status.json`, `cloud_metrics.jsonl` and `hf_job_live.log` into `$ORRERY_RUN_DIR/cloud_relay/`.
Buttons map to `POST /api/cloud/connect` (job id or auto-detect), `/api/cloud/refresh`,
`/api/cloud/disconnect` (*Local View*) and `/api/cloud/pull_snapshot` (*Sync HF → 3D Map*: pull the
newest cloud checkpoint into `cloud_relay/checkpoints/` for the Neural Map).

A pull is one bundle bound to one immutable Hub revision (`_pull_snapshot_worker`):

1. The checkpoint repo's commit sha is resolved once. The file listing, `latest.json` and the weights
   are all read from that revision, so a pointer that moves during the pull cannot mix two checkpoints.
2. The weights are the file `latest.json` names (`path`). The root `model.safetensors` is used only
   when it is that same artifact: the pointer names it, or the Hub lists it with the SHA-256 the
   pointer records. A pointer without a `path` is refused. The step always comes from the pointer.
   With the current publisher this root case never applies: its pointer always names the training
   state (`state/step_NNNNNN/training_state.pt`), and an exported safetensors file cannot share that
   hash, so every pull downloads the state (about 6 GiB). Tying the end-of-burst export to a step would
   need the publisher's release receipt; that is not built.
3. The download is staged, hashed, and checked against the pointer's `sha256` / `size_bytes` and the
   Hub's LFS hash. A mismatch is rejected ("Rejected pull: ..." in the card) and leaves no snapshot.

`cloud_relay/checkpoints/hf_step_<step>/meta.json` then records, next to the step and token fields:

| Field | Meaning |
|---|---|
| `hub_revision` | the 40-hex commit sha everything was read from |
| `weight_repo_path`, `weight_file` | path of the weights in the repo, and inside the snapshot folder |
| `weight_sha256`, `weight_size_bytes` | hash and size of the file that was read |
| `weight_verified_by` | which independent hashes it matched: `pointer_sha256`, `hub_lfs_sha256` (empty when neither was available) |
| `pointer` | the `step`, `run_id`, `path`, `sha256`, `size_bytes`, `updated_utc` of the pointer at that revision |
| `eval_step` | step of the eval shown with the snapshot (the newest one at or before it: an association, not a measurement of these weights) |
| `identity_status` | `bound` |

Checkpoints pulled before this binding existed have none of these fields. They are not rewritten; the
extractor reports them as `identity: incomplete` (§2.6) and the Neural Cathedral says "unverified
source" in the timeline label, with "pulled before the Hub revision and weight hash were recorded" in
the tick tooltip.

A failed automatic pull is not retried at once: the next one waits 10 minutes, doubling per consecutive
failure up to 2 hours, and the wait is reset by a successful pull (`pull_backoff_seconds`; the card and
the server's stderr say "auto-retry in N min"). *Sync HF → 3D Map* is not held back. At bridge start and
before each pull, a leftover `checkpoints/_incoming` folder and any training state (`*.pt`) still lying
under `hf_step_*` from a killed pull or extraction are deleted, so they cannot keep the 18 GiB
free-disk check failing.

Only one bridge per run directory pulls or cleans up. A bridge holds an exclusive OS lock on
`cloud_relay/checkpoints/.bridge.lock` for its lifetime (released when the process ends). A second
bridge on the same run directory (a second Command Center, say) logs that it runs read-only: it still
polls and shows status, `cloud_relay.snapshot_pulls_read_only` is true, and *Sync HF → 3D Map* is
refused there. It takes over on its next attempt once the first has gone.

A pull counts as done only when the extractor exits 0 and `neural_map/snapshots/<id>.json` exists
afterwards; exit 0 without that file is a failed pull and backs off like any other.

#### Model architecture panel

<img alt="Model architecture panel: a block diagram of token embedding, a decoder block repeated 20 times (RMSNorm, grouped-query attention with QK-RMSNorm, RoPE theta 10 k and value residual, RMSNorm, SwiGLU MLP) and final RMSNorm into the tied LM head; below it a specification table, a parameter budget summing to 968,973,331 with a consistency check, and the training recipe read from the newest HF checkpoint including 14 trainer flags." src="media/command_center_model_panel.jpg" width="880">

The specification comes from the export `config.json`; if none is available the panel falls back to
the constant `MODEL_SPEC_FALLBACK` in `static/app.js`, which mirrors the export config and is
hard-coded to this model's shape. The parameter budget is recomputed from the formula and checked
against the reported count. The recipe block shows the cloud checkpoint's `run_fingerprint`. Its *FP8*
row is the fingerprint's `fp8` field, i.e. the TorchAO `--fp8` path, which is off; the OCP FP8 linears
the run actually uses are enabled by `--ocp-fp8-linear` and appear in the trainer-flag list.

### 1.4 Model playground

`POST /api/playground/generate` (`run_playground_cpu` in `server.py`) runs generation on the CPU
only (it sets `CUDA_VISIBLE_DEVICES=-1` and `HIP_VISIBLE_DEVICES=-1` for the child process). Limits:
prompt 1-4,000 characters, 1-256 new tokens, temperature 0-1.5. The source checkpoint must lie inside
the run directory.

| Engine | What runs | Notes |
|---|---|---|
| `pytorch_cpu` (default) | a subprocess with the faithful `OrreryForCausalLM`, weights memory-mapped | honours the value residual; greedy, or temperature with top-p 0.9; reports `faithful_value_residual` and tokens/s |
| `sonder_infer_cpu` | `sonder-infer generate --backend llamacpp --n-gpu-layers 0` on a GGUF, 180 s timeout | the binary is found via `ORRERY_SONDER_INFER_BIN` and accepted only if it (or a sibling DLL) contains the byte strings `attn_v_residual` / `value_residual` (`find_value_residual_sonder_infer`); it is not part of this repository |

**The playground never swaps an explicitly chosen model.** If the user picks a specific checkpoint and
it has no GGUF, the request fails with an error instead of silently running another stage's GGUF
(`run_playground_cpu`). Only the `latest_pt` source may fall back to the newest exported GGUF, and the
response then carries a `fallback_note`.

Stock llama.cpp or Ollama would load these GGUFs but ignore the value residual
(`qwen3.attention.value_residual` is an extension key), so their output would not be the model's.

### 1.5 Routes

| Method | Route | Purpose |
|---|---|---|
| GET | `/`, `/index.html`, `/static/*` | page and assets |
| GET | `/api/status` | metrics, cloud relay, GPUs, coordinator/worker, jobs |
| GET | `/api/checkpoints` | local states and exports |
| GET | `/api/logs?source=…&lines=&q=` | sources `coordinator`, `worker`, `metrics`, `eval_log`, `hf_cloud`, `hf_metrics`, `job:<id>` |
| POST | `/api/control/coordinator`, `/api/control/node1` | start, resume, restart, stop the local trainers |
| POST | `/api/control/export` | CPU export via `checkpoint_pipeline.py` (`.pt` → HF safetensors → GGUF → smoke test → optional private upload) |
| POST | `/api/control/stage2_dryrun` | Stage 2 dry run |
| POST | `/api/playground/generate` | §1.4 |
| POST | `/api/cloud/refresh`, `/connect`, `/disconnect`, `/pull_snapshot` | HF cloud card |

> **In plain words.** The Command Center is a private web page on your own machine that shows how far
> training has got, how fast it is going, how much the cloud has cost, and what the model looks like
> on paper. It can start or stop the local trainers and try the model out on the CPU. It only answers
> requests from the same computer, and every button press must carry a secret code that only the page
> itself knows.

---

## 2. Neural Cathedral (`:8789`)

<img alt="Neural Cathedral with its panels: the 20-storey 3-D model in the centre, a lens and anatomy panel on the left with the plasticity lens selected, a global anatomy panel on the right with neuron energy, plasticity, circuit coupling, final-norm gain, a value-residual bar chart, norm gains and the strongest head circuits, and a timeline of 29 snapshots along the bottom." src="media/cathedral_ui_overview.jpg" width="880">

The Neural Cathedral renders, for each saved checkpoint ("snapshot"), statistics computed **from the
weights alone**. Those views do not run the model on any input, so nothing they show is an activation, an
attention pattern or a measured information flow. The one exception is **prompt mode** (§2.10), which is
off until you open it: it runs a prompt you type through a checkpoint and draws what the model did.

### 2.1 Launch

```console
CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 \
python orrery-zero/ops/neural_map/server.py --run-dir "$ORRERY_RUN_DIR" --tok-dir "$ORRERY_TOK_DIR"
```

Options (`main` in `neural_map/server.py`): `--host` (default `127.0.0.1`; any non-loopback host is refused),
`--port` 8789, `--status-url` (default `http://127.0.0.1:8788/api/status`, the Command Center, used for
live telemetry), `--watch-interval` 120 s, `--snapshot-dir` (serve snapshots from another directory, read
only), `--exports-dir` (the HF exports offered to prompt mode; default `<run-dir>/exports`), and the
read-only overlay inputs of §2.11: `--baseline-dir`, `--token-histogram`, `--fim-rate`,
`--train-state [ID=]PATH` (repeatable). The server prints `ORRERY_NEURAL_MAP_READY ...`.

The page needs Three.js r160+ (`three.module.min.js` and `OrbitControls.js`), which are **not in the
repository**: place them in `$ORRERY_RUN_DIR/neural_map/vendor/` or `orrery-zero/ops/neural_map/vendor/`
(searched in that order, `VENDOR_DIRS`).

Server routes: `GET /` (page with the CSRF token injected), `/vendor/<name>`, `/api/live` (proxy of the
Command Center status), `/api/snapshots` (index plus sync state), `/api/snapshot/<id>.json|.bin`
(path-confined), `/prompt_mode.js` and `/api/prompt/*` (§2.10), and the overlay routes `/overlays.mjs`,
`/api/overlays/run`, `/api/overlays/snapshot/<id>` and `/api/overlays/opt/<id>.opt.f16` (GET only,
§2.11); `POST /api/rescan` and `POST /api/prompt/run` need a loopback Host/Origin and `X-Orrery-Token`.
A watcher thread
re-extracts when new checkpoints appear and enough RAM is free (`maybe_sync_checkpoints`, `watcher_loop`).

### 2.2 Extracting snapshots

```console
python orrery-zero/ops/neural_map/extractor.py --run-dir "$ORRERY_RUN_DIR" [--tok-dir DIR] [--out-dir DIR] [--force]
```

The extractor runs on the CPU (4 threads). `CheckpointReader` (`extractor.py`) reads unfused HF
safetensors and fused live `.pt` states. On Windows, `checkpoint_io.open_state` uses
[PyTorch metadata inspection](https://docs.pytorch.org/docs/stable/notes/serialization.html#layout-control)
with `weights_only=True` and reads requested tensors into owned CPU buffers. This avoids the
[Windows commit charge for a full copy-on-write view](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-mapviewoffile)
of each state during comparisons. Unsupported storage layouts raise an error. Other systems retain
the memory-mapped loader with `weights_only=True`.

Sources (`discover_sources`) include live states `pt_step_*`, milestone exports `export_*`, and cloud checkpoints pulled
by the Command Center `hf_step_*`. Snapshots are archived, so they survive checkpoint rotation. They live
under `$ORRERY_RUN_DIR/neural_map/snapshots/` and are never committed. As of 2026-12-10 the run has 29
snapshots. The latest, `hf_step_0013426`, is labelled 2,457,731,072 tokens ("2.458B" in the page), but its
weights are cloud step 826, i.e. 2,440,691,712 tokens (≈2.44 B); `hf_step_0012742` is labelled 2.31 B
but holds ≈2.26 B (2,261,385,216 tokens). Both were pulled before a 2026-12-10 fix that now derives cloud
tokens from the cloud step × 262,144 tokens (ledger: "Known issues" in
[orrery-zero/ops/README.md](../orrery-zero/ops/README.md)).

The extractor is hard-coded to this model (20 layers, 16/4 heads, 5,632 neurons; constants `NUM_LAYERS` … `HEAD_DIM` in `extractor.py`).
The special-token ids and names of the live tokenizer are listed in
[TRAINING.md §1.3](TRAINING.md#13-tokenizer-tok32k_ml_v2).

### 2.3 Visual grammar

Each of the 20 layers is a horizontal **storey**; L0 sits just above the token-embedding base and L19
just below the crown. Moving outward from the axis on every storey:

```mermaid
flowchart LR
    spine["Residual spine"] --> rings["RMSNorm rings"]
    rings --> rails["V0 rails"]
    rails --> kv["4 KV heads, diamonds"]
    kv --> band["QK-norm and RoPE band"]
    band --> q["16 Q heads in 4 clusters, spheres"]
    q --> field["SwiGLU neuron field"]
```

Each element is either **measured** (driven by numbers read from the snapshot's weights) or
**structural** (an illustration of the architecture with no learned statistic behind it). The in-page
*Architecture* panel tags every element the same way.

| Element | Kind | Encoding |
|---|---|---|
| Residual spine (central column) | structural | the 2,048-wide residual stream; rising photons and band speed follow live throughput and gradient norm from `/api/live`, not the snapshot |
| Pre-attention RMSNorm ring (inner) | measured | radius and brightness ∝ mean gain of `attn_norm.weight` |
| Pre-MLP RMSNorm ring (outer, slightly higher) | measured | radius and brightness ∝ mean gain of `ffn_norm.weight` |
| KV heads, 4 per storey (diamonds) | measured | size ∝ $\sqrt{\lVert W_K\rVert \lVert W_V\rVert}$ (`kn`, `vn`); colour by lens from `kd`/`vd`; ring arc = value-projection effective rank / 128 (`vrk`) |
| Q heads, 16 per storey in 4 clusters (spheres) | measured | size ∝ output-projection norm $\lVert W_O\rVert$ (`on`); colour by lens; ring arc = effective rank of $W_Q$ / 128 (`rk`); each cluster of 4 shares the KV diamond at its focus |
| GQA fans | structural | lines from each KV diamond to the 4 Q heads that share it |
| QK-norm + RoPE band (annulus between KV and Q) | measured edges, structural rings | inner gold edge ∝ `k_norm_mean`, outer cyan edge ∝ `q_norm_mean`. Between them a plain gradient, and on the storey that is selected or under the pointer 64 rings, one per RoPE dimension pair (θ = 10,000, head_dim 128), pair 0 (wavelength 6.28 tokens) innermost and pair 63 (54,410 tokens) outermost. A ring with *n* ≥ 1 turns across the 2,048-token training window is drawn as *n* dashes, smoothed over one pixel so that dashes too fine to resolve settle at their mean brightness; a ring with less than one turn is one arc covering that fraction of the circle. Hovering brightens the ring and names the pair, its rad/token, wavelength and turns. A model with more than 64 pairs still gets 64 rings, each standing for a run of pairs and drawn with the first one's turns; the tooltip names the run. Computed from the config, nothing learned (§2.11). Without overlay data the band keeps its five illustrative dash lanes |
| Value-residual rails and taps (magenta) | measured | four rails carry layer 0's values (one per KV group) up the stack; each tap's width and brightness ∝ $\lvert 1-\lambda\rvert$; gold taps mark $1 - \lambda > 1$ ($\lambda < 0$) |
| SwiGLU neuron field (outer disc) | measured, with fixed jitter | all 5,632 neurons per storey. Radius: 5 % + 75 % × normalised energy + 20 % × a fixed per-neuron random value, of the span from the inner to the outer field radius. Angle: the `angle` channel ± 0.15 rad of per-neuron jitter, plus a twist of 0.045 rad per storey. Height: gate/up cosine clamped to ±0.8, × 0.95, plus a small hash offset. Colour by lens; a density slider subsamples, the top tail of the active lens is always drawn (neuron vertex shader in `index.html`) |
| Gate/up/down ribs | structural | two feeds (gate, up) leave the pre-MLP ring, one line (down) returns to the spine; brightness follows per-stage mean norms when the snapshot has them |
| Inter-layer circuits (curves between storeys) | measured | composition scores (§2.5): cyan Q, gold K, magenta V between adjacent layers; mint "Q2" across one skipped layer; brightness ∝ score on one scale for the whole model; only the top-% set by a slider is drawn, ranked per storey by default (*Rank links*, §2.5) |
| Embedding base (point cloud under L0) | measured | up to 960 token embeddings projected on a fixed 3-D PCA basis; colour = token category (special, keyword/operator, syntax, identifier, general text) |
| Under-trained token rings (on the embedding base) | measured | a solid pink ring for every id **never seen in training data** (zero count in the shard token histogram) and a dashed amber ring for every **weak** id (seen in training, but among the 50 rows most aligned with the mean of the never-seen rows), at the row's own PCA position, 19 px at any distance, each with a dark outer stroke. The two flags differ in shape as well as colour. Rows that land on one point get one count label on a leader line (a small count badge when a storey is selected or the view is steep) and one tooltip listing them; a single ring's tooltip gives the token text, its score, rank, shard count and row norm (§2.11) |
| Tied-embedding ribbons (two helices, cyan to gold) | structural | the input embedding and the LM head are one matrix; photons run both ways to say "shared", not "flow" |
| Crown | measured | gold ring radius and crown size ∝ mean gain of the final RMSNorm |
| Attention-mask plate (small panel by the base) | structural | causal ∧ same-document mask, drawn for three example documents; not data |
| Pulse wave up the storeys | event marker | a DiLoCo merge in local mode, a saved checkpoint in cloud mode, or a manual replay |

<img alt="Close-up of storeys L4 to L18 from an oblique angle: Q-head spheres in blue, grey and gold shades with rank rings, KV diamonds near the axis, the bright central spine with norm rings, and the faint neuron point field extending outward." src="media/cathedral_storeys_L10_L14.jpg" width="880">

<table>
<tr>
<td width="50%"><img alt="Top-down view of the stack: four spiral arms of Q-head spheres around a bright central spine, each arm one GQA cluster, twisting slightly from storey to storey, surrounded by the faint neuron field." src="media/cathedral_top.jpg"></td>
<td width="50%"><img alt="View from inside the residual spine looking up: concentric cyan, violet and gold norm rings, KV diamonds and Q-head spheres around a bright central glow." src="media/cathedral_inside_spine.jpg"></td>
</tr>
<tr>
<td>Plan view. The four arms are the four GQA clusters of each storey; they twist by 0.045 rad per storey (`TWIST`), a layout choice, not data.</td>
<td>Camera inside the spine at L10, looking toward the crown (75° field of view).</td>
</tr>
</table>

### 2.4 Lenses

A lens chooses what colour encodes (`setLens`; order `plasticity`, `energy`, `cos`, `depth`, then the
overlay lens `NorMuon row gain`, index 4, which `overlays.mjs` adds):

| Lens | Neurons | Heads | Scale |
|---|---|---|---|
| **Plasticity ΔW** | `delta` (relative change since the baseline snapshot) | Q: $\tfrac12(\Delta W_Q + \Delta W_O)$; KV: $\tfrac12(\Delta W_K + \Delta W_V)$ | window centred on the snapshot's mean Δ, sized from the mean-to-95th-percentile spread; heads stretched over their 5th-95th percentile |
| **Energy ‖W‖** | `energy` | Q: $\sqrt{\lVert W_Q\rVert \lVert W_O\rVert}$ | same construction from energy statistics |
| **Gate·Up cosine** | `cos`, fixed scale −0.45…+0.45 | KV-group tint (no head value) | fixed |
| **Layer depth** | storey index L0…L19 | storey index | fixed |
| **NorMuon row gain** | NorMuon's per-row normalisation gain of the neuron, $\sqrt{g_\text{gate}\,g_\text{up}}$ (§2.11). Above 1×: a row whose orthogonalised update has been small, boosted toward the average. Below 1×: a row whose update has been large, damped. It is not the size of the step the row takes | Q: mean gain of the head's 128 Q rows; KV: $\sqrt{\bar g_K\,\bar g_V}$ | one symmetric log scale with 1× at the centre: both ends are the same ratio from 1×, set by the wider of the 5th and 95th percentile over all neurons, and the tick labels are the gains drawn there. Neutral grey, a greyed bar and a "—" tick = no optimizer state for this snapshot |

Because the plasticity and energy scales are re-fitted for every snapshot, colours compare elements
**within** one snapshot; the same colour in two snapshots does not mean the same value.

<img alt="The same view in four lenses side by side: plasticity (mostly blue with scattered gold and pink), energy (cyan and pale tones, brighter rings in the upper storeys), cos (blue-violet with cyan accents), and depth (a gradient from blue at the base to warm orange at the top)." src="media/cathedral_lenses.jpg" width="880">

### 2.4.1 Full-lifetime & commit comparisons (`0.12 B → 19.63 B`)

Ten real lineage checkpoints (`0.50 B`, `1.00 B`, `2.25 B`, `9.00 B`, `12.01 B`, `12.73 B` Stage 1 end, `16.34 B` Stage 2 mid, `18.26 B` Stage 2 pre-decay, `19.04 B` Stage 2 winner, and `19.63 B` Stage 2.5 8K `s2278`) extracted against one shared `semantic_basis.npy` and rendered pulse-free (`#chk-lights`/`#chk-pulses` off) with commit `a07b525`, paired with archival `0.12 B*` / `1.49 B*` frames:

- **Full lifetime (`2×6`):** [`media/cathedral_lifetime_energy.jpg`](media/cathedral_lifetime_energy.jpg) · [`media/cathedral_lifetime_plasticity.jpg`](media/cathedral_lifetime_plasticity.jpg)
- **Six-milestone hero strip:** [`media/cathedral_milestones_hero.jpg`](media/cathedral_milestones_hero.jpg) (current hero: [`media/cathedral_hero.jpg`](media/cathedral_hero.jpg); archival Stage 1 `2.44 B` hero: [`media/cathedral_hero_s1_2.44B.jpg`](media/cathedral_hero_s1_2.44B.jpg))
- **Plan view & `L13` pivot evolution (`2×5`):** [`media/evolution_phases_top.jpg`](media/evolution_phases_top.jpg) · [`media/evolution_phases_L13.jpg`](media/evolution_phases_L13.jpg)
- **Renderer commit comparison (`cb6950d` vs `a07b525`):** [`media/cathedral_commit_compare.jpg`](media/cathedral_commit_compare.jpg)

<img alt="Twelve-panel full-lifetime Energy progression of zero-core-1b-gqa from 0.12B through 19.63B." src="media/cathedral_lifetime_energy.jpg" width="880">

<img alt="Side-by-side 2x2 renderer commit comparison between cb6950d and a07b525 on Stage 2 winner s17050." src="media/cathedral_commit_compare.jpg" width="880">

### 2.5 What the numbers mean

All quantities are computed from weights by `extractor.py`; no data passes through the model.

**Per neuron** $j$ of a layer (stored as 4 float16 channels; `extract_snapshot`):

| Channel | Definition | Range / caveat |
|---|---|---|
| `energy` | $\big(\lVert g_j\rVert\,\lVert u_j\rVert\,\lVert d_j\rVert\big)^{1/3}$ with $g_j, u_j$ the gate and up rows and $d_j$ the down column (L2 norms, floor $10^{-12}$) | a size measure, not an activation |
| `cos` | $\cos(g_j, u_j)$ | −1…1; layer statistic `pos_cos_pct` = share with cos > 0.1 |
| `angle` | $\operatorname{atan2}$ of $d_j$ projected on the first two axes of a fixed PCA basis | the basis = top-3 right singular vectors of 4,096 evenly spaced, mean-centred embedding rows of the newest checkpoint at first build, cached as `semantic_basis.npy`; a position in that frozen basis, **not** a semantic label |
| `delta` | $\tfrac12\Big(\frac{\lVert g_j(t) - g_j(t')\rVert}{\lVert g_j(t')\rVert} + \frac{\lVert d_j(t) - d_j(t')\rVert}{\lVert d_j(t')\rVert}\Big)$, $t'$ = the snapshot's delta baseline (below) | the up row is not included; for the first snapshot (no baseline) it is a proxy $\lvert e_j - \tilde e\rvert / \tilde e$ (energy vs layer median), clamped to [0, 2], not a weight change |

**Per head** (`extract_snapshot`). Query head $h$ belongs to KV group $\lfloor h/4 \rfloor$.

| Field | Definition |
|---|---|
| `qn`, `on` | Frobenius norms of the head's $W_Q$ slice (128 × 2,048) and $W_O$ column slice (2,048 × 128) |
| `qd`, `od` | relative changes $\lVert W(t) - W(t')\rVert_F / \lVert W(t')\rVert_F$ |
| `rk` | effective rank of the $W_Q$ slice as a participation ratio, $\operatorname{tr}(G)^2 / \operatorname{tr}(G^2)$ with $G = W W^\top$; between 1 and 128 (`effective_rank`) |
| `kn`, `vn`, `kd`, `vd` | the same norms and changes for a KV head's $W_K$ and $W_V$ slices |
| `krk`, `vrk` | participation ratios of the $W_K$ and $W_V$ slices |

The participation ratio equals 128 when all 128 singular values of the slice are equal and approaches 1
when one direction dominates. It describes the spread of the weight spectrum, not which positions or
tokens a head attends to.

**Per layer** (`extract_snapshot`): mean and standard deviation of `attn_norm`/`ffn_norm`
gains, `q_norm_mean`, `k_norm_mean`, `value_lam` (raw $\lambda$; none at L0), `value_resid_gain`
$= 1 - \lambda$ (fixed 1.0 at L0, the source of $v_0$), MLP energy mean/p95/max, Δ mean/p95, mean cos,
`pos_cos_pct`, mean gate/up/down norms, and a 12-bin energy histogram.

**Circuits** (`extract_snapshot`; `ds` recomputed by `_recompute_circuit_deltas`). For a destination head in layer $l+1$ and a source head in
layer $l$:

$$
s_Q = \frac{\lVert W_Q^{(l+1)}\, W_O^{(l)} \rVert_F}{\lVert W_Q^{(l+1)} \rVert_F\, \lVert W_O^{(l)} \rVert_F}
$$

and likewise $s_K$, $s_V$ per KV head. The snapshot keeps the 3 strongest sources per destination
(`sl, sh, dl, dk, dh, s`, and `ds`, the change in score since the preceding snapshot on the timeline), plus the 4 strongest
two-hop "Q2" scores ($l-2 \to l$) per layer. These composition scores ignore the norms, RoPE and the
softmax that sit between the two matrices; they are not a measurement of information flow.

`ds` is a number only when the edge has a prior score. Being absent from the previous snapshot's
retained edges is not a score: such an edge has `ds = null` and `dstate = "untracked"` (`"first"` when
there is no previous snapshot), the inspector shows "new" in place of a number, and it is left out of
`circuit_delta_mean` and of the *Growing Circuits Only* view. To close that gap each snapshot also stores the
full score table (`<id>.edges.f32`, §2.6): all 19 × (16×16 Q + 4×16 K + 4×16 V) = 7,296 adjacent scores and
all 18 × 16×16 = 4,608 two-hop scores. When the previous snapshot has a table, every retained edge gets an
exact `ds`. `global_stats` states which case applied:

| `global_stats` key | Meaning |
|---|---|
| `circuit_delta_basis` | `full_table` (prior scores from the previous snapshot's table), `retained_topk` (only its retained edges were available), `none` (first snapshot) |
| `circuit_delta_matched`, `circuit_delta_untracked` | retained edges with and without a prior score |
| `circuit_delta_mean` | mean `ds` over the matched adjacent (Q/K/V) edges; `null` when there are none |
| `circuit_selection_new`, `circuit_selection_dropped` | edges that entered and left the retained set since the previous snapshot |

The inspector shows these next to the Δ baseline ("Δ vs 2.381B · 60 measured · 12 new").

**Which circuits are drawn** (`selectCircuits`). The scene draws the *Circuit Top-% Cutoff* of the
retained circuits inside the *Layer Window*. *Density & Filters → Rank links* says how that top-% is
taken, and the choice is stored in `localStorage` (`orrery.neuralMap.circuitRank`: `storey` or `model`):

| Rank links | Kept | Use it for |
|---|---|---|
| **per storey** (default) | for each destination storey, the top-% of the circuits that arrive in it: `max(1, round(count × % / 100))`, ranked inside that storey | seeing every storey's strongest links |
| **whole model** | the `max(16, floor(count × % / 100))` strongest circuits of all storeys together | comparing storeys: where the strongest links of the model are |

In a window that holds few circuits, *per storey* also shows at least 16 in all, filled up with the
strongest of the rest, as *whole model* always did. With a selection both show the selection's own circuits.
*Growing Circuits Only* uses the same rule on the rise `ds` in place of the score.

The reason for the default: scores are not equally high in every storey. On `pt_step_0025379` each storey
from L2 to L19 has 76 retained circuits (L1 has 72), the mean score is 0.025 to 0.030 for L1–L13 and 0.023
to 0.024 for L14–L19, and at 5 % the whole-model ranking draws 72 circuits of which one arrives in L14 and
none in L15–L19: the links stop two thirds of the way up. Ranked per storey, the same setting draws four
circuits into every storey (76 in all).

**Brightness is never rescaled per storey.** In both modes it is the circuit's score on one scale: from the
lowest to the highest score among the circuits drawn, whatever their storey. A storey whose links are weaker
is therefore dimmer, which is what the scores say; only the selection is per storey. Brightness is relative
to the circuits drawn, not an absolute score: change the cutoff or the layer window and the same circuit can
be drawn brighter or dimmer.

The curve (`circuitBoost`, with `str` the circuit's place between the lowest and highest score drawn, 0 to 1):

| Rank links | Colour is multiplied by | Why |
|---|---|---|
| whole model | `0.16 + 0.84 · str²` | unchanged: the few strongest circuits stand out |
| per storey | `0.26 + 0.74 · √str` | most circuits drawn per storey are weak (on `pt_step_0025379` the upper storeys lie at `str` 0 to 0.1). With `str²` all of them sat on the floor and looked alike; the square root spreads the weak end, so a weaker link is visibly dimmer than the next one, and still clearly dimmer than a strong one |
| a selection (either) | `0.22 + 0.6 · str` | unchanged |

**Embeddings** (`select_embedding_tokens`, `extract_snapshot`): 960 tokens: the 24 special ids 0-23,
then code keywords until the list reaches 240 entries (so at most 216 keywords), then a stratified
sample) projected on the PCA basis, scaled by the snapshot's 95th
percentile, with norm `n` and relative change `d`.

**Delta baseline.** Weight changes (neuron Δ, head `qd`/`od`/`kd`/`vd`, embedding `d`) are measured
against the snapshot's *delta baseline*: the snapshot that was newest when this one was extracted,
recorded as `delta_baseline_id` and shown in the timeline bar ("ΔW measured vs …"). It is not
necessarily the neighbouring snapshot on the timeline: `hf_step_0013426` is measured against the
2.224 B hand-off export (+234 M tokens by label), `pt_step_0011202` against the 1.00 B export
(+933 M tokens). Circuit `ds` is the exception and uses the preceding timeline snapshot (`sync_all`).

**Snapshot validation numbers.** `val_loss`/`val_bpb` in a snapshot are not evaluated on that
checkpoint. For a local snapshot, `lookup_step_telemetry` uses the latest recorded sync and evaluation
at or before the saved step in the same run. The label reports committed tokens. A snapshot with
unknown progress remains in the API with a null count, outside the token timeline. A rescan can
correct measurements for an available local checkpoint. Cached snapshots whose source has rotated
out keep their historical measurements. Cloud snapshots pulled before the 2026-12-10 fix carry the
evaluation that was current at pull time (for `hf_step_0013426` the cloud-step-1,000 evaluation,
val_loss 1.6145, val_bpb 0.7585); later pulls use the evaluation at or before the checkpoint's own step
(`eval_at_or_before` in `hf_cloud_bridge.py`).

<img alt="Inspector on layer 13, query head 15 in KV group 3: W_Q and W_O norms 52.29 and 57.95, plasticity 22.7 and 19.9 percent, effective rank 43.7 of 128, value-residual 1 minus lambda 1.834 so lambda is minus 0.834, norm gains, a GQA grid of the layer's 16 heads with their ranks, an MLP energy histogram, and four connected circuits with scores near 0.025." src="media/cathedral_ui_inspect_L13.jpg" width="880">

The inspector above shows L13 query head 15, the narrowest query head at the latest snapshot
(effective rank 43.7 of 128), with $1 - \lambda = 1.834$ for its layer.

### 2.6 Snapshot format

| File | Content |
|---|---|
| `<id>.json` | schema `orrery-neural-map-v1`: `id`, `label`, `tag`, `kind`, `step`, `global_tokens`, `val_loss`, `val_bpb`, `timestamp_utc`, `prev_id`, `extract_wall_s`, `arch`, `global_stats`, `layers`, `circuits`, `embeddings` |
| `<id>.bin` | float16 array [20 layers, 5,632 neurons, 4 channels: energy, cos, angle, delta], C order, 901,120 bytes (`extract_snapshot`) |
| `<id>.edges.f32` | little-endian float32, 11,904 values, 47,616 bytes: the adjacent block (for each destination layer 1..19: Q[dst_q][src_q], K[dst_kv][src_q], V[dst_kv][src_q]; 7,296 values, 29,184 bytes) then the two-hop block (for each destination layer 2..19: Q2[dst_q][src_q]; 4,608 values). `edge_table_index` gives the row of an edge. Read by the extractor only; the page does not download it |
| `index.json` | `updated_utc`, `count`, `snapshots[]` with `json_url`, `bin_url` and `identity` for each (`sync_all`) |

Two blocks were added to `<id>.json` on 2026-12-10; snapshots written before then lack them and are
still read:

- `edge_table`: `schema` (`orrery-edge-table-v1`), `file`, `dtype` (`<f4`), `bytes`, `adjacent_count`,
  `skip2_count`, the head counts and the row `order`. A snapshot without it has no table: deltas against it
  fall back to its retained edges (`circuit_delta_basis = retained_topk`). `--force` re-extracts a
  snapshot whose checkpoint file is still on disk and writes its table; nothing is backfilled otherwise.
- `identity` (HF cloud snapshots): `status` (`bound` or `incomplete`), `hub_revision`, `weight_sha256`,
  `weight_repo_path`, `step`, and `missing` (the fields that are absent). It is copied from the
  checkpoint's `meta.json` when the snapshot is extracted. In `index.json` every entry has an `identity`:
  `bound`, `incomplete` (an HF cloud snapshot extracted without the binding), or `local` (a checkpoint
  read from the run directory, which was never downloaded).

### 2.7 Timeline

The bottom bar lists the loaded snapshots in token order with the val-loss series above them.
*Morph* plays through them, interpolating every measured quantity between neighbouring snapshots
(the label then reads "Morphing A → B · tokens · %"). The bar also states which checkpoint the
plasticity Δ is measured against.

**Live.** *Morph* loops over all snapshots and stops wherever it is, and a new checkpoint is only
followed while the playhead is on the newest one. The **Live** chip under *▶ Morph* says which state
the timeline is in, and is the way back:

| Chip | Means | Pressing it (or the **L** key) |
|---|---|---|
| **● Live** (lit, `aria-pressed="true"`) | the playhead is on the newest snapshot, or gliding to it: a new checkpoint is shown as soon as it arrives | nothing, and no frame is drawn |
| **↩ Live** | *Morph* is playing, the playhead is on an older snapshot, or a snapshot is held (`__orreryCam.setSnapshot`, prompt mode) | stops *Morph*, releases the hold, and glides to the newest snapshot (a jump with reduced motion). From there new checkpoints are followed again |

**L** works anywhere except in a text field, a select or another typing control, like **H**, **A** and
**T**; with Ctrl, Alt or Cmd it is the browser's. The toast of a checkpoint that arrives while you are
elsewhere names it: "New checkpoint … is on the timeline · your position is kept · ↩ Live (L) goes
to it". Starting *Morph* from the newest snapshot still restarts at the first one.

The chip is rewritten only when the state can change (a playhead move, a glide starting, play or
pause, a hold): it has no timer and asks for no frame. Pressing it costs the frames of the glide, and
of the change flash that any move to a newer snapshot shows (§2.13); then the page is idle again
(§2.12). It shares the second row of the timeline controls with the speed select, so the bar is no
wider than before, at any window width.

<img alt="Six frames of the same camera pose in the plasticity lens at 0.12, 0.51, 0.99, 1.49, 1.98 and 2.46 billion tokens (the last labelled 2.46 billion, weights at about 2.44 billion), each coloured by change against its own delta baseline: the first frame is uniformly dark blue, the 0.51 B frame is dominated by gold and pink in the middle and upper storeys, and later frames return to mostly blue with scattered warm accents." src="media/evolution_plasticity.jpg" width="880">

The 0.12 B frame shows the first-snapshot proxy (no baseline), not a weight change, and every frame's
colour scale is fitted to that frame (§2.4).

<img alt="Six frames of the same camera pose in the energy lens at 0.12, 0.51, 0.99, 1.49, 1.98 and 2.46 billion tokens: cyan and pale storeys over blue lower storeys, with the overall pattern changing little between frames." src="media/evolution_energy.jpg" width="880">

### 2.8 Automation hook `window.__orreryCam`

For scripted screenshots the page exposes `window.__orreryCam` (`index.html`, comment block above its
definition). The page itself never calls it. Every call is instant (no easing), turns auto-orbit off
when it moves the camera, and draws one frame before returning.

| Member | Behaviour |
|---|---|
| `ready` | Promise resolving to `true` once the first snapshot set is drawn (`false` if none loaded) |
| `setView({azimuthDeg, elevationDeg, distance, target, fov})` | orbit pose around `target` (azimuth 0 = +Z, 90 = +X). An omitted or unusable `fov` means the page default (`bounds().defaultFov`, 46°), **not** the previous call's, so a `setView` after a wide-angle `setCamera` is framed normally |
| `setCamera({position, target, fov})` | free pose (e.g. inside the spine); an omitted `fov` keeps the current one |
| `getView()`, `bounds()`, `layerY(l)`, `presets`, `applyPreset(name)` | current pose; scene radii and heights; storey height; preset names (`overview`, `core`, `top`, `embed`, `elevation`, `crown`). `applyPreset` also restores the default fov |
| `select({layer, head?, kind?})`, `clearSelection()` | select a storey (`'LAYER'`), a query head (`'Q'`) or a KV head (`'KV'`); redraws without moving the camera |
| `setLens(name \| index)` | `plasticity`, `energy`, `cos`, `depth` |
| `snapshots()` | `[{id, label, global_tokens, kind}]` in timeline order |
| `setSnapshot(id \| index)` | Promise. A string is an id, an integer an index into `snapshots()`. Puts the timeline exactly on that snapshot with no morph, stops playback, and **holds** it: a live poll that finds a newer checkpoint no longer moves the playhead (a user timeline action releases the hold). Resolves to `{index, id, label, global_tokens, kind}` once bound and drawn, or `false` for an unknown reference. The camera is not moved |
| `labelRects()` | read-only: where the scene's labels are on screen after the last drawn frame, in CSS px (storey labels with `shown` / `lit`, captions, the mask plate and its side, floating labels, prompt mode's rows). See §2.16 |
| `setChrome(false)` | hides all 2-D panels, toasts, tooltips and the vignette |

### 2.9 Plain-language summary

> **In plain words.** The Neural Cathedral turns a saved copy of the model's numbers into a 3-D
> building. Each floor is one layer. Spheres and diamonds are the attention heads, the outer cloud of
> dots is the layer's 5,632 neurons, the pink rails show how much each layer borrows from the first
> layer, and the base and the crown are the shared word table. Colours and sizes come from measurements
> of the stored numbers (how big they are, how much they changed since an earlier save, named in the
> timeline bar). It is a
> picture of the model's *anatomy*, not of the model *thinking*. To see the model at work, open
> **Prompt** (§2.10): you type some code, the model reads it once, and the same building lights up
> with what each neuron, attention head and layer did for the word you point at.

### 2.10 Prompt mode

Prompt mode runs one prompt through one checkpoint, optionally lets the checkpoint continue it (the
**output**), and draws three measured things on the tower for every token of prompt and output.
Open it with **▶ Prompt** in the top bar. A panel replaces the inspector on the right and the three
prompt lenses replace the weight lenses on the left. **✕ Exit prompt mode** (panel head, left dock and
top bar) puts everything back, including the selection and the timeline: a run moves the playhead to the
weight snapshot of the checkpoint that ran (so the neurons sit where that checkpoint puts them) and holds
it there; Exit returns the playhead, playback and live-follow to what they were. The frontend is `neural_map/prompt_mode.js`, the backend
`neural_map/inference.py`; `index.html` only publishes `window.__orreryPromptHost`.

**Using it.** Pick a checkpoint, type or paste code (or load one of the two examples), press **Run**
(Ctrl+Enter in the text box; Tab indents, and **Esc then Tab**, or Shift+Tab, leaves the box). A line under the box repeats
those keys. After a run the text box folds to one line until it is focused again, the server-limits and
mask paragraphs fold to a one-line summary (a warning always opens them), and focus moves to the selected
token chip. The token strip then shows the prompt
as the tokenizer split it (`·` space inside a token, `␣` a token that is one space, `⏎` newline, `⇥` tab).
Keys **1 / 2 / 3** switch between the three lenses from anywhere outside a text field. A prompt longer
than the cap is cut, and a gold TRUNCATED line under the status and in the strip heading says so. Click a token, or focus the strip and use
←/→ (↑/↓ move by 8, Home/End jump), to choose the token everything else refers to. After a run the
last token is selected.

**Output.** *Output tokens* (slider or number, 0 to 256, default 48) is how many tokens the checkpoint
generates after the prompt; 0 generates nothing and the run is the plain prompt run. The **Sampling**
disclosure holds temperature (0 = greedy, the default: each step takes the most likely token; a sampling
temperature is between 0.001 and 5, and the page sends steps of 0.01), top-p and
seed (used only above temperature 0; an empty seed lets the server draw one, and the run reports it, so any
sampled output can be reproduced). The settings and the Play rate are kept in `localStorage`
(`orrery.prompt.generation.v1`). Generation stops at the end-of-sequence token, at `<|file_sep|>` (a
document boundary), at the cap, or when prompt + output reaches the 512-token window; the reason is
printed.

After a run the output tokens follow the prompt in the same strip, after an `output ▸` line that says
who generated them and how (`generated by <checkpoint>, greedy` or `…, sampled, T=…, top-p=…, seed=…`).
They have a dashed gold border and a tinted fill, and the stop reason closes the strip. That line and
the end of the strip are the one place each where the label and the stop reason are printed. The
**Output** box shows the same continuation as plain text (without a final stop token), about six lines
before it scrolls, with a **Copy** button. The box folds to its heading, and stays as it was left
(`localStorage`, `orrery.prompt.output.open.v1`); its note about how output is measured is folded unless
it has a warning. The strip, **▶ Play output** and the three lens tabs form one block that stays at the
top of the panel while the rest scrolls under it, so the tabs are in view at 1366 × 768 as well; in a
window that short the lens detail itself is reached by scrolling the panel or folding the Output box.
Stepping is the same for all tokens: ←/→ and Home/End cross from prompt to output and back.
**▶ Play output** steps through the output tokens once at the chosen rate (1, 2, 4 or 8 tokens per
second) and stops at the last one; a click on a token, a key, a new run or Exit stops it earlier. It
starts at the first output token, or after the selected token when that is inside the output. Play is a
chain of single timeouts: each step is an ordinary token selection, which asks the page for the frame it
needs, and once it ends no timer and no frame is pending.

When an output token is selected a box says how it was chosen: `chosen with p = …` (the probability of
that token in the model's distribution at the step that produced it), whether that was greedy or sampled
(for a sampled token also its rank and its probability in the distribution actually drawn from, after
temperature and top-p), and the top 5 tokens of that step with the chosen one in gold. The token at
position *t* is chosen from the model's output at position *t* − 1; the server stores that position with
every output token and the box names it, with a button that opens the logit lens there. The three lenses
at the selected output token itself work exactly as for a prompt token. For screen readers the box is not
a live region (it is rebuilt at every step): a selection the user makes is announced once, a play is
announced once when it ends, and each alternative's accessible name carries its token id and probability.
A sampling probability that is positive but too small to print is shown as `<1e-6`; an exact 0 means the
token was outside the top-p nucleus.

| Lens | On the tower | In the panel |
|---|---|---|
| **Activations** | The neuron field shows `silu(gate(x)) · up(x)`, the input of `down_proj`, for all 112,640 neurons. Warm = positive, blue = negative; colour and point size ∝ √(\|a\| / scale). The scale is the 99.9th percentile of \|a\| for the run (all activations of a short prompt; an even sample of them for a long one, and the legend says which), so stepping through tokens keeps one scale. The ramps keep their hue at the top (amber, blue) and never reach white. Heads are grey in this lens | Scope toggle: **This token**, **Max over prompt** (per neuron, the activation of largest magnitude, sign kept; on its own scale, the 99.9th percentile of the 112,640 peaks, and with somewhat smaller, fainter points: on the per-token scale most upper-storey neurons sit at the top and add up to white) or **Mean over prompt** (mean \|a\|, one teal ramp, scaled to the 99.9th percentile of the per-neuron means). The 8 strongest neurons, and the share of each layer's neurons above a quarter of the scale |
| **Attention** | Q-head spheres are coloured by the entropy of that head's attention from the selected token, as a fraction of the maximum log₂(visible tokens): pale gold = all weight on one token, blue = spread evenly; a token that sees only itself has no entropy to measure, so its heads stay grey and its grid cells are hollow | A 20 × 16 grid of the same entropies (click a cell or a sphere to pick a head). The token strip is filled by where the selected token attends: the picked head, or the mean of a storey's 16 heads, of the 4 query heads on a KV head, or of all 320. For a picked head, its full T × T matrix |
| **Logit lens** | One label per storey with the 5 most likely next tokens if the model stopped after that layer, whole percents. In a window narrower than 1500 px the labels carry the top 3 only, because five entries run under the panel and are clipped there; the panel table always has all 5. Gold = the model's final answer; a gold frame and ◆ mark the first layer where the answer is top-1 | The same table with finer percentages, the embedding row (`emb`, before layer 0), and a sentence naming the layer where the answer first becomes top-1 and, if it drops out again, the layer from which it stays |

**The intra-document mask.** The run uses the regime the model trains in (`packed_doc_mask=True`):
a `<|file_sep|>` token starts a new document, attention never crosses it, and RoPE positions restart at
0. The strip prints one heading per document with its token range and RoPE positions; in the Attention
lens, tokens the selected token cannot see are hatched (purple = other document, grey = future); the
matrix shows the hidden earlier documents as solid purple blocks below the diagonal. Document ids and
positions are read back from the mask and the RoPE call the model actually made. The panel states the
result of three checks (it warns if any fails): the mask equals causal ∧ same document; the documents
are the ones the `<|file_sep|>` ids define; the positions restart at 0 in each. In the matrix a masked
future cell is neutral grey, apart from the dark blue of weight 0, and a prompt with more tokens than the
matrix has pixels is max-pooled, so a single strong cell is never lost. The *Two files* example shows it.

**What is and is not measured.**

- Measured from the run: neuron colour and size, Q-head colour, the strip fill, the matrix, every
  logit-lens token and percentage, the timings in the status line. That holds for output tokens too:
  after generating, the server runs the same single traced forward pass over prompt + output, so nothing
  shown at an output token is an estimate. The two whole-run scopes are then labelled *Max / Mean over
  prompt + output*.
- Output tokens are generated by the checkpoint, not typed, and every place that shows them says so
  (the strip line, the Output box, the token tooltip, the caption). The probability and the top 5 shown
  for a chosen token are the generation step's own numbers. The server also compares them with the
  traced pass at the position before (same model, same regime) and the Output box reports the result:
  whether the top token agreed at every step, and the largest probability difference.
- Not measured by a run, and labelled so in the legend: where a neuron sits (still its weight statistics
  from the timeline snapshot), head sizes, rings and rails (weight statistics), and the KV diamonds
  (drawn grey: nothing is recorded per KV head). Circuits and photons are switched off on entry, through
  their own checkboxes, and restored on exit; they are weight statistics and would read as the prompt
  flowing.
- A token that sees only itself (the first token of a document) has entropy 0 by construction. Its
  heads are drawn grey rather than coloured as "focused".
- Before the first run nothing prompt-driven is drawn, and the legend says so.
- After a run the timeline is moved to the weight snapshot of the checkpoint that ran, when the viewer
  has it (`export_<name>`), so that neuron positions and activations belong to the same weights. If it
  does not, the panel says the positions come from another checkpoint.

**Limits.**

- The logit lens applies the final RMSNorm and the tied LM head to a middle layer's residual stream.
  Only the last layer was trained to feed that head, so earlier rows are an approximation; the last row
  is the model's real output (tested to equal its logits).
- Attention weights are recomputed from the exact q, k and mask tensors each layer passed to
  `scaled_dot_product_attention`, in float32. The model itself runs in bf16, so they can differ from the
  internal values in the last bits. Activations are stored as float16.
- At most 512 tokens, prompt and output together; a longer prompt is truncated and the status line says
  so in capitals. Prompts are capped at 32,768 characters. A prompt that fills the window gets no output
  (stop reason `window`); at most 256 output tokens per run.
- Generation uses the regime of the trace. With the intra-document mask only the last document of the
  prompt (from its last document-start token) can influence the next token, so only that document is fed,
  with a KV cache, on the plain causal path; this is the same function as the packed-row forward at the last
  position (tested against it step by step, in fp32).
- The document-start token is whatever the checkpoint's `config.bos_token_id` says, because that is what
  the model's mask uses; this page calls it `<|file_sep|>`. In the 1B exports the two are the same id
  (15; `<eos>` is 2). When a checkpoint is loaded the server compares `config.bos_token_id` with the
  tokenizer's `<|file_sep|>`; if they differ it logs a warning, reports it in `checkpoint.arch`
  (`file_sep_id`, `doc_start_is_file_sep`), and the mask paragraph of the panel opens with it.
- A model without a KV cache (no `use_cache` / `past_key_values` in its forward, `NotImplementedError`, or
  no cache returned) is generated from by recomputing the whole forward pass at every step. That is much
  slower, and it is never silent: the status line and the Output note say `slow path: no KV cache (reason)`,
  and the run carries `generation.decode` = `"recompute"` with `decode_reason`. Any other error of the
  cached forward is treated as a bug and reported, not hidden behind the slow path.
- The server runs in bf16 by default. There the cached step and the traced pass can round differently, and
  a near-tie between two tokens can then come out the other way in the logit lens of the token before. The
  run measures this (`generation.trace_check`) and the Output note shows the result, as a warning when the
  top token differs anywhere. The probabilities in the "chosen" box are always the generation step's own.
- A run cannot be cancelled from the page once it is posted. One run at a time still holds while it
  generates (a second run is answered 409), and the idle unload cannot drop the model under it.
- One run is kept on the server. A second browser tab that runs a prompt replaces it, and the first tab is
  told to run again (HTTP 410).
- Only this architecture is drawn (20 GQA layers, 16 query heads, 5,632 neurons, one SwiGLU expert); a
  checkpoint of another shape is refused with the reason.
- The 3-D lens labels reach roughly 350 px to the right of the spine in a 900 px-high window; in a narrow window the panel covers
  their ends. The panel table always has all of them.

**CPU cost** (measured 2026-12-10 on the `1b-stage-4.28B-cloud` export, Ryzen 9 9900X3D, 4 torch
threads, bf16, while a cloud relay and both viewers were running):

| Prompt tokens | Forward | Logit lens | Total per run |
|---|---|---|---|
| 16 | 0.10 s | 0.11 s | 0.23 s |
| 81 | 0.23 s | 0.32 s | 0.6 s |
| 154 | 0.40 s | 0.61 s | 1.1 s |
| 327 | 1.09 s | 1.31 s | 2.6 s |
| 512 | 1.9 s | 1.9 s | 4.1 to 4.2 s |

Generation adds its own time before that pass, and the pass then covers prompt + output (read its cost
from the table at the combined length). Generation was **not measured on the 1B export** for this
change (no 1B checkpoint was loaded on the development machine, which was short of RAM). Measured, on the
same CPU with 4 threads, fp32, random weights:

| Model | Output tokens | Generate | Rate | Traced pass after it |
|---|---|---|---|---|
| test model (3 layers, hidden 32, 0.02M parameters) | 48 | 0.05 s | about 900 tokens/s | 0.005 s (58 tokens) |
| tower-shaped stand-in (20 layers × 16 heads × 5,632 neurons, hidden 64, 22M parameters) | 48 | 0.33 to 0.41 s | 118 to 145 tokens/s | 0.07 s (81 tokens) |

**Estimate for the 1B export, not a measurement:** each step is one forward pass of one token with the KV
cache. The table above gives about 0.07 s for a very short pass plus 2 to 4 ms per extra token, so a step
should cost roughly 0.07 to 0.15 s (7 to 14 tokens/s): about 3 to 7 s for the default 48 output tokens
and 18 to 40 s for 256, before the traced pass. The status line of every run prints the measured
generate time and tokens/s, and while a run is in flight the page shows the server's progress
(`generating: 17 of 48 tokens`), read from the status route once a second; no 3-D frame is drawn for it.

The first run also loads the model: 7.0 s cold, 2.9 s when the file was still in the OS cache. Stepping
to another token costs no model time (5 to 35 ms for the three reads). Server process memory: 2.9 GB
working set with the model resting, **4.0 GB peak working set** and 4.9 GB peak commit during the
512-token runs. The model is CPU only (`CUDA_VISIBLE_DEVICES=-1` is set before torch is imported), uses
at most 4 threads, is loaded on the first run and dropped after 5 minutes without a request. A load is
refused when free RAM is below 1.6 × the weight file + 2 GB (4.9 GB for this export), and a run that
arrives while another is in progress is refused (HTTP 409), not queued.

**Endpoint contract** (`inference.py`; schema `orrery-prompt-run-v1`). Errors are `{"error": text}` with
the status shown. An unexpected failure answers 500 with the exception type only; the detail, which can
carry local paths, goes to the server log. A model whose stack is not one plain pass (anything in the
model's own `split_blockers()` list: recursion, an adaptive loop, PKM memory, the loop conditioner, MoR
gating, the prelude-anchor value residual, U-Net skips) is refused with 422. When the run the page holds was replaced by another
tab (410), the page clears everything and asks for a new run.

| Route | Returns |
|---|---|
| `GET /api/prompt/status` | `{available, checkpoints: [{name, snapshot_id, global_tokens, step, val_loss, weights_bytes, weights_sha256, …}], limits: {max_prompt_tokens, max_prompt_chars, max_new_tokens, default_max_new_tokens, max_temperature, min_temperature, threads, device, precision, idle_unload_s, concurrent_runs}, loaded, busy, busy_seconds, progress, run_id}`. `progress` is `{phase: "load" \| "generate" \| "trace", generated, max_new_tokens}` while a run is in flight, else null. Checkpoints are the `<exports-dir>/<name>/hf` directories, newest first; the hash is quoted from `stage_receipt.json`, not recomputed |
| `POST /api/prompt/run` | Body `{"checkpoint": name, "text": prompt}`, at most 262,144 bytes, with `X-Orrery-Token`. Optional generation fields: `max_new_tokens` (integer 0 to 256, default 48), `temperature` (0 = greedy, the default, or 0.001 to 5), `top_p` (above 0, at most 1, default 1), `seed` (integer 0 to 2³² − 1; omitted: the server draws one for a sampled run). A value of the wrong type or out of range is a 400; nothing is clamped silently. Returns the run: `run_id`, `checkpoint` (with `arch`), `n_tokens` (prompt + output: everything traced), `n_tokens_full` and `truncated` (about the prompt), `tokens: [{i, id, text, shown, doc, pos, doc_start}]`, `docs: [{doc, start, end, pos_first, pos_last}]`, `mask: {intra_doc_active, regime, matches_doc_ids, doc_start_id, doc_start_token}`, `shapes`, `act_scale: {p50, p99, p999, max, mean_abs_p999, sampled, of}`, `timing`, and for the output: `prompt_len`, `output_len`, `stop_reason` (`"eos"`, `"file_sep"`, `"max_new_tokens"`, `"window"`, or null when none was asked for), `generation: {max_new_tokens, budget, temperature, top_p, seed, mode: "greedy" \| "sampled", decode: "kv_cache" \| "recompute", decode_reason, context_start, eos_id, file_sep_ids, trace_check: {top1_match, max_abs_dp}}`, `output: {start, text, ids, stop_token_included}`. Each output token (index ≥ `prompt_len`) also carries `output: true` and `gen: {from_pos, p, rank, mode, p_sampling, top: [{id, text, p, p_sampling, chosen}] × 5}`, where `from_pos` = `i` − 1 is the position whose output chose it. `timing` gains `generate_s`, `trace_s` (the traced pass: `forward_s` + `lens_s`) and `tokens_per_s`. With `max_new_tokens: 0` the tokens, arrays and every earlier field are those of the prompt-only run. 400 bad body, empty prompt or bad generation field, 403 no token, 404 unknown checkpoint, 409 busy, 413 too large, 422 unsupported architecture, 503 not enough RAM |
| `GET /api/prompt/token?run=&pos=` | `{pos, allowed_sources, entropy_max_bits, entropy_bits[layer][head], lens: [{stream, after_layer, top: [{id, text, p}] × 5, final_p, final_rank}] × 21, final: {id, text, p, first_top1_stream, stable_top1_stream}}`. Stream 0 is the embedding, stream *s* the residual after layer *s* − 1 |
| `GET /api/prompt/acts?run=&scope=token\|peak\|mean[&pos=]` | little-endian float16, `[20, 5632]` (225,280 bytes) |
| `GET /api/prompt/attn?run=&pos=` | little-endian float16, `[20, 16, T]`: where token `pos` attends, per query head |
| `GET /api/prompt/attn_head?run=&layer=&head=` | little-endian float16, `[T, T]`, row = reading token, column = token read |

A reader with a `run` id the server no longer holds answers 410. When `inference.py` cannot be
imported (no torch, for example) every `/api/prompt/*` route answers 503 with the reason and the rest of
the viewer is unaffected.

For scripted captures the page exposes `window.__orreryPrompt` (`open`, `close`, `setText`, `run`,
`selectToken`, `setLens('acts' | 'attn' | 'lens')`, `setScope('token' | 'peak' | 'mean')`,
`setGen({max_new_tokens, temperature, top_p, seed, rate})`, `setOutputOpen(bool)`, `playOutput(rate)` (a promise: true when it
reached the last output token), `stopPlay`, `state`).

#### Compare checkpoints

**Compare checkpoints** (the button beside **Run**) answers one question: with the prompt pinned and
"correct" defined, at which saved checkpoint does the model first get it right? It runs the same prompt
on every HF export, oldest first (`global_tokens`; an export without a token count goes last), and
shows pass or fail per checkpoint in a table and on the training timeline. All of it lives in the panel
fold of the same name; the weights of the comparison are never drawn in 3-D until you click a result.

Two scoring modes:

- **Next-token probe** (teacher-forced; nothing is generated). The prefix is the prompt box and the
  target is the text that should come next, typed into *Target*; when the target is more than one
  token, its **first** token is scored and the row says so in a visible note. Or select a token of a run in the strip and
  press **Use selected token**: the tokens before it are the prefix, sent as the same token ids to every
  checkpoint, and that token is the target (this also works for a generated token). Per checkpoint the
  server records the target's rank and probability in the model's final output, the strongest competitor
  (the most likely other token), the five most likely tokens, and the target's rank and probability in
  the logit lens of every residual stream. **Pass: no token is more likely than the target in the final
  output** (rank 1). An exact tie for first place passes by that rule and is shown as such: the row reads
  "rank 1 (tied)" with a note giving the number of tokens at exactly the same probability (`ties`).
  *Leads from* is the first stream where the target ranks first, and "kept from L*n*" the stream from
  which it stays first to the output. A stream whose lens is not finite (NaN or inf) gets no rank and is
  never a lead (a NaN compares false with everything and would otherwise read as rank 1); the cell says
  where the lens could not be read ("lens not finite at L3").

A prompt longer than the 512-token window is **not cut** for a comparison, in either mode. `/run` cuts a
long prompt and says so; here the cut would remove the *end* of the prompt, so the probe would rate the
target after a different token and a generated answer would continue different text. The checkpoint gets
no verdict and its row shows the reason (the count depends on each checkpoint's tokenizer).
- **Generated answer.** Every checkpoint continues the prompt **greedy** (temperature 0, no sampling,
  the same `generate` as a run) for at most the chosen number of tokens (default 32, cap 64), and the
  answer is scored as text by one rule: *exact match* after trimming whitespace at both ends; *contains
  any of* a list of accepted strings (one per line, case-sensitive, at most 16); or a *wildcard
  pattern* found anywhere in the answer (below).

**Generated code is never executed.** Scoring by running the answer against tests is not supported:
there is no sandbox on this machine, and running model output as Python without one is unsafe. The form
says so, the status route reports `limits.compare.code_execution: false`, and no rule name exists for it.

**The wildcard rule.** A pattern of at most 200 characters in which `*` matches any run of characters
(including none, and including line breaks), `?` matches exactly one character, and every other
character matches itself, case-sensitively. There is nothing else: no escapes, classes, groups, anchors
or repeats, so `( ) + [ ] \\ . ^ $` are ordinary characters, and a literal `*` or `?` cannot be asked
for (`?` matches one, as it matches any character). The pattern passes when it matches **anywhere in the
answer**: it is not anchored to the start or the end, as if it were written `*pattern*`, and the form
says so. `return a ? b` passes on `  return a + b⏎`; `def *(*):` passes on any answer with such a line;
`*` alone passes on every answer, the empty one included. The result's `matched` is the stretch that
matched: the match that ends first, and of those the shortest.

It is matched by a loop in `inference.py` (`wildcard_search`) that tracks which pattern positions are
reachable after each character: at most two passes over the answer, O(answer length × pattern length)
in the worst case, no backtracking and nothing compiled. 100 stars against 2,000 characters take about
a millisecond. An answer over 65,536 characters (64 tokens never come near it) gets no verdict.

**Regular expressions are not offered.** Compiling a pattern from a request can take unbounded time and
memory before any matching timeout applies (nested groups with `+` cost gigabytes in the compiler), and
this server shares a PC with a training run; two rounds of rules on the pattern text did not close that.
`inference.py` imports no regular-expression module, a test checks it, and `rule: "regex"` is a 400 that
names the wildcard rule.

**One model at a time.** The comparison runs on one worker thread that holds the same lock as a normal
run for its whole length, so the two never overlap: a run during a comparison, or a comparison during a
run, is answered 409, and **Run** is disabled while a comparison is in flight. The server drops the
model in memory before it reads the next checkpoint, so two are never held (a test counts live models
before every load). The last checkpoint stays in memory under the usual 5-minute idle rule. A
checkpoint that cannot be loaded (not enough free RAM, an unsupported architecture) or scored gets an
error row with the reason and the comparison goes on. **Cancel** stops before the next checkpoint, and
between two generated tokens; a model load or forward pass in progress finishes first, and finished
results are kept.

**Cache.** Finished results are kept in memory per (checkpoint weight file: name, size and mtime;
precision; scoring spec), 256 entries. The same comparison again is answered in the reply to the
request itself, with no model loaded and even while a normal run holds the lock; a comparison that
adds a checkpoint measures only the new one. Errors and cancelled checkpoints are not cached, and the
cache does not survive a server restart.

**Reading the result.**

- The table has one row per checkpoint: name, training tokens, ● PASS / ✕ FAIL / ○ no verdict, the
  target's rank and probability with the strongest competitor (or the generated text, under a column
  headed *Answer (greedy)*), and where the target takes the lead. Everything needed to read a row is
  text in the row: a note when the target ties for first place, when a typed target is scored on its
  first token only, or when the lens and the output disagree on the rank; the whole error text of a
  checkpoint without a verdict; and a small line with how a generated answer ended (token count, stop
  reason, the matched text) and the timings (total, load, forward or generate, "from the cache"). The
  tooltip of the detail cell only adds precision (token ids, unrounded probabilities, the uncut answer).
- The timeline gets one marker per compared checkpoint at its training-token position: a green disc for
  a pass, a red cross for a fail, a hollow grey ring for a checkpoint without a verdict (waiting,
  cancelled, error). Shape and colour both carry the state.
- The summary names the **first observed pass** and the fail before it: "First observed pass between
  2.22B and 2.90B tokens (fails at …, passes at …)". On the timeline the first observed pass is ringed
  and joined to that fail by a dotted line. It is never called "learned at": a comparison sees the
  saved checkpoints and nothing between them, and the summary ends with "Resolution is limited to the
  saved checkpoints". A checkpoint without a verdict inside the bracket is named: the first pass may
  be earlier.
- **Later regressions stay visible**: a fail after the first observed pass is tagged *regression* in
  the table, ringed in red on the timeline and listed in the summary.
- Under the table the fail before the first observed pass and that pass are set side by side as text:
  the two greedy answers, or the two top-5 lists with the target marked.
- **Clicking a checkpoint name** runs that checkpoint in normal prompt mode with the pinned prompt: a
  probe runs the prefix alone, selects the token whose output predicts the target and switches to the
  logit lens; a generated answer is generated again greedy with the same cap and its first output token
  is selected. When the probed token was itself generated by another checkpoint, the run shows the
  prompt only and the status line says so.

Following a comparison draws no 3-D frame: the page reads the status route once a second and changes
text and table rows, and the markers are handed to the 2-D timeline canvas only when a checkpoint
finishes. A read with nothing new touches no table row and not the text pair, so keyboard focus and
scroll positions stay where they are; a row that did change is replaced alone and keeps the focus if it
had it.

The progress is two lines. `#pm-cmp-progress` is a polite live region (`role="status"`, never changed,
errors included): it is written only when a checkpoint finishes or the state changes (started, cancel
asked for, done, cancelled, failed, an error message), so a screen reader announces those and nothing
else. `#pm-cmp-tick` below it holds what moves every second (the current checkpoint and phase, the
generated-token counter, the elapsed seconds) and is not a live region.

When the server stops answering in the middle of a job, the page waits longer before each next read
(2, 4, 8, 16 s), and after 5 unanswered reads in a row (about 30 s) it stops following the job, says so,
keeps the results it has, and enables **Run** and **Start comparison** again; **Check again** reads the
job once more and resumes following it if it is still running. The job itself is not touched: the server
still refuses a run with 409 while it is on. Exit takes the markers off the timeline and stops the reads (the job goes on on the server);
opening prompt mode again reads the job the server holds, also after a page reload.

**Cost.** Each checkpoint that is not cached costs a model load. From the numbers measured on the live
1B server (load 7.1 s, generation 16 tokens/s, a traced pass 0.4 s, 4 threads, bf16), a five-checkpoint
comparison is **estimated, not measured**, at about 38 s for a probe (5 × (7.1 + 0.4) s; the probe's
forward pass is lighter than the traced pass used here), about 46 s for a generated answer at the
default 32 tokens (5 × (7.1 + 2.0) s) and about 56 s at the cap of 64 (5 × (7.1 + 4.0) s). The first
checkpoint costs no load when it is the one already in memory.

| Route | Returns |
|---|---|
| `POST /api/prompt/compare` | Starts a comparison; with `X-Orrery-Token`. Body: `mode` (`"probe"` or `"generate"`), optional `checkpoints` (a list of export names; left out: all), and for a probe exactly one of `text` (the prefix) and `prefix_ids` (1 to 512 token ids) plus exactly one of `target` (text, at most 512 characters) and `target_id`; for a generated answer `text`, `rule` (`"exact"`, `"contains"`, `"wildcard"`) with `expected`, `accept` (1 to 16 strings) or `pattern` (a wildcard pattern of at most 200 characters; `"regex"` is refused with 400), and optional `max_new_tokens` (1 to 64, default 32). `source_text` and `source_pos` are optional notes for a `prefix_ids` probe (the prompt text and position it came from); they are echoed and not scored. A field of the other mode, or `temperature` / `top_p` / `seed`, is a 400: comparisons are greedy. Everything is validated before any lock is taken. Answers **202** with the job (below). 400 bad body or field, 403 no token, 404 unknown checkpoint or no export, 409 a run or comparison in progress, 413 prompt too large |
| `GET /api/prompt/compare/status` | `{schema: "orrery-prompt-compare-v1", job}`; `job` is null before the first comparison, else `{job_id, state: "running" \| "done" \| "cancelled" \| "error", utc, spec, rule_text, precision, total, finished, cached, cancel_requested, current: {index, name, phase: "load" \| "tokenize" \| "probe" \| "generate" \| "score", generated, max_new_tokens} \| null, error, elapsed_s, results}`. `results` is in training order, one per checkpoint: `{name, snapshot_id, global_tokens, step, val_loss, state: "pending" \| "running" \| "done" \| "error" \| "skipped", cached, pass: true \| false \| null, error, timing: {load_s, tokenize_s, forward_s, lens_s \| generate_s, tokens_per_s, score_s; total_s, threads, device, precision}}` plus `probe: {prompt_tokens, prompt_tokens_full, truncated, target: {id, text, n_tokens, first_token_only}, rank (0 = first), p, ties (other tokens at exactly the target's probability), competitor: {id, text, p}, top: [{id, text, p, target}] × 5, streams: [{stream, after_layer, finite, rank, p, top_id, top_text, top_p}] × 21 (rank, p and top are null when `finite` is false), first_lead_stream, stable_lead_stream, nonfinite_streams, lens_matches_output (null when the last stream is not finite)}` or `generated: {prompt_tokens, prompt_tokens_full, truncated, text, n_tokens, stop_reason, stop_token_included, decoding: "greedy", decode, decode_reason, matched}`. `truncated` is always false (a prompt over the window is an error of that checkpoint). Results appear as each checkpoint finishes |
| `POST /api/prompt/compare/cancel` | Asks the running comparison to stop (with `X-Orrery-Token`; no body). Returns the job; a no-op when none is running |

`GET /api/prompt/status` also carries `compare: {job_id, state}` (null before the first comparison) and
`limits.compare` (the caps above, `max_wildcard_chars`, `regex: false`, `code_execution: false`); while a comparison runs,
`busy` is true and `progress.phase` is `"compare"`. For scripted captures `window.__orreryPrompt.compare`
has `open`, `setForm({mode, target, rule, answer, max_new_tokens})`, `setSubset(names | null)`,
`useSelected`, `start`, `cancel`, `poll`, `openResult(name)` and `state`.

**Lost graphics context.** The logit-lens labels are textures made with the page's `canvasTexture`
(pixels, not a live canvas), so they come back intact when the browser's GPU process restarts. The one
2-D canvas of prompt mode, the attention matrix, is drawn again once per recovery through
`__orreryPromptHost.repaint`, which the page calls from the same `repaintPanels` as its own panels; the
comparison markers return with the timeline. The rest of the panel is DOM text.

### 2.11 Training-signal overlays

`overlays.py` (server side) and `overlays.mjs` (page side) add signals that are not in a snapshot's weight
statistics. Each is tagged **measured** (read from a checkpoint, a training state, a metrics log or an
evaluation receipt) or **structural** (computed from the run's configuration). Where the source is absent
the page says so ("not recorded", "no optimizer state for this snapshot", "no benchmark receipt"); nothing
is filled in. Everything is read-only on checkpoints, states and logs.

**Extraction.** Run-level data is computed on request from `metrics.jsonl` and
`cloud_relay/cloud_metrics.jsonl`. Per-snapshot data needs the checkpoint (and, for the optimizer, a
training state), so it is written once to sidecars under `$ORRERY_RUN_DIR/neural_map/overlays/`:

```console
CUDA_VISIBLE_DEVICES=-1 python orrery-zero/ops/neural_map/overlays.py --run-dir "$ORRERY_RUN_DIR" \
    [--out-dir DIR] --tok-dir "$ORRERY_TOK_DIR" --token-histogram "$SHARDS/token_histogram.npy" \
    [--fim-rate R] [--train-state [ID=]PATH ...] [--only ID ...] [--no-hash] [--force]
```

`<id>.json` holds the under-trained scan, the optimizer summary, the FP8 facts of the state, the run
that wrote the state with its schedule config (`state_run`), the SHA-256 of the weight file and the inputs
the sidecar was built with; `<id>.opt.f16` is a little-endian float16 `[20, 5632, 2]` array (gate-row and
up-row gain of every neuron); `model_config.json` is the first export's `config.json` subset. A sidecar is
written when it is missing, with `--force`, or when an input it was built without has arrived (a token
histogram, a training state, the weight file); a rewrite after the weights have left the disk keeps the
scan and hash made while they were there. The server's watcher runs the same sync when it was started with
`--token-histogram` or `--train-state`; when nothing needs writing it loads nothing, and a state given
without an `ID=` prefix is opened once to find its snapshot and not again while the file and the snapshot
list are unchanged. `snapshot_dir` and `overlay_dir` are parameters of `sync_overlays` and `handle_get`
(default `neural_map/snapshots` and the `overlays` directory beside it); the server always passes
`<run-dir>/neural_map/overlays`, so `--snapshot-dir` stays read only. A logged `lr_mult` is looked up in the
snapshot's own run log; only an export may borrow the other run's record, the panel says which log it came
from, and a borrowed multiplier is never multiplied by a base LR. A cloud snapshot without its own state shows
"peak LR and scheduled multiplier: not recorded for this snapshot", with another relay state's config on a
separate hint line. A `--train-state` file that does not exist is skipped with a log line, with or without an
`ID=` prefix. The optimizer overlay uses the same checkpoint reader as the extractor. It reduces
one tensor at a time and closes the state before opening the next. A
state without an `ID=` prefix is matched to snapshots by step, or for a cloud state by hand-off tokens +
`tokens_seen`; before it is used its norm gains and value lambdas are compared with the snapshot's
(`state_consistency`), and a state that does not match is reported as `state_mismatch`, not shown.

| Signal | Kind | Source | What is shown |
|---|---|---|---|
| Under-trained tokens | measured | `eval/undertrained_tokens.py` on the snapshot's `embed_tokens.weight` and the shard `token_histogram.npy` | Rings on the embedding base (§2.3), a legend entry for each kind, a Global Anatomy card with the count of ids never seen in training data, and the full list in the panel (weak ids first, each group under its own header). Score = cosine of the row to the mean of the never-seen rows. "Never seen" is a statement about the training data; the Optimizer tab's "rows the optimizer never updated" is a separate test on `exp_avg_sq` and can be 0 while this count is not |
| RoPE spectrum | structural | `rope_theta`, `head_dim` of the trainer's `run_config.model_config` (else a checkpoint `config.json`); window = training `seq_len` | The 64 rings of the selected or hovered storey's band (§2.3) and a wavelength chart with the training window marked |
| Document mask | structural | `intra_doc_mask`, `bos_token_id` of the same config | A note in the band tooltip and the *RoPE & mask* tab: on packed training rows positions restart at each `<\|file_sep\|>` and attention is blocked across files. The live mask demo is not part of this panel |
| Optimizer state | measured | `optimizer_state_dict` of a training state | *Optimizer state* tab: momentum Frobenius norm of every Muon tensor per layer, the NorMuon row-gain range per layer, AdamW `exp_avg_sq` (mean, max, zero share) for the embedding, norm gains and scalars, and the number of embedding rows whose `exp_avg_sq` is all zero. The *NorMuon row gain* lens (§2.4). Without a state the tab says how to supply one and lists the snapshots that have one as buttons |
| Schedule | structural curves, measured points | local: last `run_start` of `metrics.jsonl` and `diloco_sync` records. Cloud relay: `extra.run_config` of a supplied relay training state, `cloud_relay/handoff_receipt.json`, cloud `train` records | *Schedule* tab: the **local run_start schedule** (WSD: warmup, stable, decay) with its decay start and FP8 → BF16 switch, both labelled as the local config's; the **cloud relay schedule** as a band starting at the hand-off when a relay state records it, otherwise "not recorded (cloud relay runs its own schedule)"; the recorded `lr_mult` of each run; the hand-off line; a diamond and a chip for the logged LR at every snapshot; "you are here" and a marker for live |
| FP8 precision | structural or measured, per run | local: `lowprec_opts` of the last `run_start`, and the trainer's `ocp_fp8_decay_to_bf16` record when it has been logged. Cloud: the snapshot's own relay training state. `orrery/lowprec_training.py` | *FP8 precision* tab: the regime of the selected snapshot and of every snapshot, each from the config of the run that trained it; a cloud snapshot without its own state reads "not recorded"; whether the state stores any scale or amax tensor |
| Benchmark | measured | `<label>.baseline.json` receipts in `--baseline-dir` ([EVALUATION.md §3](EVALUATION.md#3-what-a-receipt-contains)) | *Benchmark* tab: anchor BPB and macro BPB; per suite pass@1 with its 95 % interval and validity flag, repetition rate, output-limit rate, EOS and stop-string rates. A suite that is not `ok` shows its status and no rate |

**What NorMuon stores, and what the lens shows.** For every Muon-handled matrix the optimizer state holds
`momentum_buffer` (same shape as the weight) and, with NorMuon, `normuon_v` of shape `[rows, 1]`: one
second moment per output row, `v ← β₂ v + (1 − β₂) · mean over columns of (orthogonalised update)²`
(`normuon_normalize_` in `orrery/muon.py`). The update of a row is divided by `sqrt(v) + 1e-8`, and each
matrix block is then rescaled to the Frobenius norm it had before. The lens shows that division as a
**row gain** relative to the block: `g_j = inv_j / rms(inv)` with `inv = 1 / (sqrt(v) + 1e-8)`
(`normuon_row_gain`); 1× is the block's RMS gain.

Read it as follows. A gain above 1× marks a row whose orthogonalised update has been *small*; NorMuon
boosts it toward the block average. A gain below 1× marks a row whose update has been large and is damped.
The gain is **not** the size of the step the row takes, and not a learning rate: it cancels the row's own
update norm, so after it the rows' steps are about equal. On a tall block driven through momentum,
Newton–Schulz and NorMuon with rows of very different gradient scale, the gain's 5th–95th percentile range
spans a factor of 7.9 while the rows' step norms span 1.37, and the two are uncorrelated (r = −0.09); the
gain tracks the inverse of the row's orthogonalised-update norm (r = −0.99 in log space).
`test_row_gain_is_the_factor_normuon_applies` and `test_row_gain_is_not_the_step_size` pin both statements.

Blocks follow the trainer's split of the fused projections: `gate_up_proj` is two blocks of 5,632 rows
(gate, up), so each neuron has two gains and the lens shows their geometric mean; `qkv_proj` is three
blocks (Q 2,048 rows, K 512, V 512), summarised per head; the rows of `o_proj` and `down_proj` are
residual-stream dimensions, not neurons or heads, so they appear in the tab as per-tensor ranges only. A
row whose `v` is 0 has never been updated and is drawn as "no data".

**Mapping state entries to names.** The state is keyed by parameter index, so names are rebuilt by the
grouping rules of `HybridMuonAdamW.from_model` (Muon, AdamW with decay, AdamW without decay, in that
order) and checked: the groups must be exactly those pools with those sizes, and every buffer shape must
equal its parameter's. Anything else (a separate embedding or head group, an Engram table, frozen
parameters, int8 momentum) is reported as `mapping_failed`.

**Two runs, two configs.** The cloud relay is a separate `train_lm` run started by
`ops/stage1_cloud_relay.py` with its own arguments (its own warm-up, total tokens and FP8 flags), so the
local `run_start` record says nothing about it. Every snapshot is put on one side: *cloud* when its training
state counts tokens from the hand-off and was not written by a local run id, when it was pulled from the
relay's checkpoints (`hf_cloud`), or when it is an export from after the hand-off; *local* otherwise (a
`live_pt` checkpoint is a file of the local run directory, and the export at the hand-off is the local run's
last state). A local snapshot uses the local `run_start` config. A cloud snapshot uses the schedule and FP8
config recorded in its own training state; without one its regime, peak LR and scheduled multiplier are
"not recorded (cloud relay runs its own schedule)". When another relay state has been supplied, its config
is drawn as the cloud relay schedule and named as a hint on such snapshots ("applies here only if this
snapshot comes from the same relay run"), never shown as the snapshot's own regime. Whenever the local
switch point appears (chart, cards, notices) it is labelled as the local config's.

**FP8.** With the `tensorwise` recipe each FP8 matmul computes its scale on the fly, `amax(|x|) / 448` for
the forward E4M3 operands and `/ 57344` for the backward E5M2 gradient. The cached weight scales are
module buffers registered with `persistent=False`, so no scale and no amax history reaches a training
state; the tab says so and shows the regime per snapshot instead. For the local run the switch is where
the trainer logged `ocp_fp8_decay_to_bf16` (measured) once that record exists, and until then the configured
point `floor((1 − fp8_decay_to_bf16_frac) × total_tokens)` of the last `run_start` record (structural). For
a relay state the same formula is applied to its own config, counted from the hand-off. When a local
snapshot's own training state records another `fp8_decay_to_bf16_frac`, a "Configs disagree" notice sits
above the cards; on a cloud snapshot the notice reads "Two runs, two configs".

**Receipt matching.** A receipt belongs to a snapshot when one of its `checkpoint.weights_sha256` values
equals the snapshot's weight hash (`identity.weight_sha256` of a cloud snapshot, or the hash of the
safetensors file recorded in the overlay sidecar); failing that, when its `checkpoint.label` equals the
snapshot's `tag` (the export directory name) and the receipt's `training_progress` step and global tokens,
where both sides record them, equal the snapshot's. A label match with different progress is refused and
the reason says so. The tab says which rule matched and whether progress was cross-checked; a label match
is the weaker one. Without receipts the tab reads "No benchmark receipt for this snapshot".

Page controls: the *Training signals* button in the top bar, or `T`, opens the panel and `Esc` closes it
(both go through the page's `keyAction`, so not while typing, on key repeat or under the Architecture
dialog); focus moves to the active tab and returns to the button. Its tabs are Schedule, Optimizer state,
FP8 precision, Benchmark, Under-trained tokens and RoPE & mask; `←`/`→`/`Home`/`End` move along them. The
two extra Global Anatomy cards are buttons that open the matching tab. Below 1,180 px the panel spans the
window like the Architecture overlay and its tab row scrolls sideways. If the prompt-mode panel
(`#pm-panel`) is on screen, the panel pulls its own edge in instead of covering it. `window.__orreryOverlays`
(`open(tab)`, `close()`, `current()`, `markers()`, `markerScreen(i)`, `optReady()`, `rope`) is an automation
hook, unused by the page.

A snapshot with no overlay document answers 404 on `/api/overlays/snapshot/<id>`. The page asks again
after 2 s, 4 s, 8 s, 16 s and 30 s, then stops (six tries); a failed try draws nothing. *Rescan* and a
reloaded snapshot index start the count again.

### 2.12 Rendering on demand, idle and ambient motion

The scene is drawn **only while something changes**. The page shares its GPU with the training job
it shows, and every frame it draws competes with training. With nothing moving and the pointer away,
it draws no frames, and *Render Quality* reads `idle`.

| Situation | Frames |
|---|---|
| New data (a snapshot, a live poll that changes the scene), a selection, lens, toggle, slider, resize, an overlay or prompt-mode change | one frame, plus as many as the motion it starts needs |
| Motion that ends by itself: camera travel, timeline glide, the sync wave, orbit damping after a drag or wheel, hover and selection emphasis, a change light (§2.13) | every display frame until it ends (in an unfocused window: at the ambient frame rate, 12 frames per second at least) |
| Motion the user started: *Morph* playback, *Auto-Orbit* | every display frame while the window is focused |
| Nothing above (idle), or the window is not focused | the **Ambient frame rate** setting: *Off* (default) = none; *6*, *12*, *24*, *30* = that many frames per second; *60* = every display frame |
| Tab hidden | none; one frame when it is shown again |

**Ambient motion** is the shader pulses on the neuron field and spine, the photons, and the rotating
heart and crown. It advances on every frame that is drawn for another reason and holds still
otherwise, so a view left alone is a still picture of the current data. Two sliders under *Render
Quality* change that:

| Slider | Values | Default | `localStorage` key | Stored as |
|---|---|---|---|---|
| **Ambient frame rate** | *Off*, 6, 12, 24, 30, 60 fps | *Off* | `orrery.neuralMap.ambientMotion` | `off`, `6`, `12`, `24`, `30`, `60` |
| **Ambient speed** | 0.25× to 3× in steps of 0.25 | 1× | `orrery.neuralMap.ambientSpeed` | the number, e.g. `1.5` |

*Ambient frame rate* is how many frames per second are drawn while nothing changes, and in an
unfocused window. Any value other than *Off* keeps the ambient motion moving while idle, keeps
*Morph* and *Auto-Orbit* going at that rate in an unfocused window, and **draws frames continuously
for as long as the tab is visible**: GPU time taken from training, more of it at a higher rate. With
*Off*, nothing is drawn while idle, and *Morph* and *Auto-Orbit* wait in an unfocused window and
resume when it is focused.

- *6*, *12*, *24* and *30* are paced by one timer, followed by one animation frame. The ticks keep to
  an even timeline, so a rate that does not divide the display rate (24 on a 60 Hz display) averages
  out to the chosen rate and never exceeds it. On a display slower than the chosen rate the display
  rate is the limit.
- *60* means the display rate: every animation frame, with no timer. On a 144 Hz display that is 144
  frames per second. It is the same in an unfocused window; a window the browser throttles or stops
  (covered, minimised) draws as often as the browser allows.
- An earlier version of the page stored `low` for its *Low* button. That value is read as 12 fps and
  rewritten as `12`. Any other unknown value is read as *Off*.

*Ambient speed* is how fast the ambient motion moves, and nothing else: it does not change how many
frames are drawn, so with *Ambient frame rate* *Off* the motion still advances only on frames drawn
for another reason. It scales the clock the pulses, photons and rotations run on, so moving the
slider changes their pace without a jump. The pulse and photon speed also follows the training
throughput from `/api/live` (0.5× to 2.6×, 1× at 18,000 tokens per second or with no reading); the
slider multiplies on top of that. It also sets the pace of the photons on the tied embedding strands
and of the beat of the selection halo, which run on the same clock. *Morph* playback, *Auto-Orbit*,
camera travel, the sync wave and the lights of *Light Up Changes* (§2.13) keep their own speed.

Motion that ends by itself still finishes in an unfocused window, at the ambient frame rate and at
12 frames per second at least. Using the pointer or keyboard on the page counts as focus for 1.5 s,
so a wheel-zoom on an unfocused window is smooth. Typing in a text field (the prompt box) and turning
the wheel over a panel do not count and draw nothing: neither changes the scene.

*Auto-Orbit* is **off by default**: it draws every frame for as long as it is on. Turning it on or off
with the button is remembered in the browser (`localStorage`, `orrery.neuralMap.autoOrbit`); reduced
motion and the automation hook switch it off without changing what is remembered. The live
orb in the top bar changes size once for each answered `/api/live` poll (every 2.5 s) and holds still
when the link is lost.
`prefers-reduced-motion` still means no motion: no ambient motion at any frame rate or speed, no
easing, no orbit.

*Auto* quality measures the frame rate only over a full second of consecutive display-rate frames
while the page is in use. Idle gaps, timer-paced frames and single frames are not read as a slow GPU
and do not lower the resolution. Neither is a second of display-rate frames (*Ambient frame rate*
*60*) during which the window was unfocused: its rate is shown, and not used.

The *Render Quality* readout is `state · resolution × · neuron density %`, rewritten after every
frame. The states:

| Readout | Meaning |
|---|---|
| `N fps` | the last full second of consecutive display-rate frames, kept until the next one or until drawing stops. With *Ambient frame rate* *60* this is also the idle and unfocused state |
| `— fps` | drawing at the display rate, no full second measured yet (also the text before the first frame) |
| `≤N fps` | a timer-paced rate, `N` = 6, 12, 24 or 30: the *Ambient frame rate* while idle or unfocused, motion that ends by itself finishing in an unfocused window (`≤12 fps` with *Off* or *6*), or a step pulse of *Light Up Changes* (`≤30 fps`, §2.13) |
| `waiting for focus` | *Morph* playback or *Auto-Orbit* is on, the window is not focused and *Ambient frame rate* is *Off*: no frames until the window is focused (the *Pause* and *Auto-Orbit: ON* buttons keep their state) |
| `idle` | nothing is moving: no frames (also while a still change light is held, §2.13) |
| `paused` | the tab is hidden |

For add-on code: `requestRender()` (also `host.requestRender` for `overlays.mjs` and `prompt_mode.js`)
must follow every change to what the scene shows; a change without it is not drawn until the next
frame something else asks for. Prompt mode has no frame loop: the page calls its `host.onFrame` once
per drawn frame.

### 2.13 Light Up Changes

*Anatomy Visibility → Light Up Changes* (on by default) lights the circuits when training changes the
model. There are two sources, and the legend under the toggles names the source of each colour.
**None of the lights is an activation**: nothing here shows which circuits a prompt uses (that is
prompt mode, §2.10).

| Light | When | What is lit | Measured from |
|---|---|---|---|
| **Flash** (1.4 s) | the timeline moves to a newer snapshot: a scrub, a glide, *Morph* playback, or a new snapshot from the watcher that the playhead follows | circuits that **entered** the retained top set: a warm white light travelling from the source head to the target, brightest for the highest score. Circuits whose score **rose**: a glow in one fixed orange-red (`#ff6b4a`), scaled by the rise; a rise under a tenth of the largest one is left out. Circuits that **fell or left** the set: a short, dim, cool blue glow. The heads at both ends light with their circuit | weights: the retained circuits of the snapshot against the snapshot before it on the timeline, the same deltas as the *Growing Circuits* view (§2.5) |
| **Step pulse** (0.6 s, 30 frames per second) | an answered `/api/live` poll reports a higher `step` than the previous answered poll | a pale light running through the circuits on screen, from the lowest storey up. Brightness 0.3 to 1: the larger of grad norm ÷ 1.5 and the change in train loss ÷ 0.1 since the previous poll | telemetry: `step`, `grad_norm`, `loss` |
| **Sync pulse** (1.2 s) | a poll reports a DiLoCo sync (`diloco_version` rose) or, in HF-cloud mode, a saved checkpoint: the same events as the wave | the step pulse at 1.5 times the brightness. If the timeline shows the latest snapshot, the 16 circuits that entered its retained set and the 16 that rose most are brighter still | telemetry for the event; weights for which circuits stand out |

A flash compares a snapshot with the one directly before it, also when the playhead jumped over
several. Moving to an older snapshot, the first snapshot shown, and a snapshot with no earlier one
(`circuit_delta_basis` `none`) light nothing. Moving the playhead to any other snapshot ends the
light that was running, so the changes of a newer snapshot never glow over an older one.

Which circuits can light:

- A **flash** uses every retained circuit of the snapshot that lies inside the *Layer Window*, or
  that belongs to the selection. It does **not** follow the *Circuit Top-% Cutoff*: a circuit that
  entered, rose or fell is lit whether or not the cutoff draws it.
- A **step pulse** and a **sync pulse** run along the circuits that are on screen, so the cutoff,
  *Rank links* (§2.5), the window, the selection and *Growing Circuits Only* all limit them. With
  *Rank links* on *per storey* (the default) there are circuits in every storey, so the pulse runs to
  the top; on *whole model* it stops where the drawn circuits stop. The extra circuits a sync
  picks out follow the flash rule.
- With *Inter-Layer Circuits* off there are no lights.

One light runs at a time: a flash replaces a pulse, a sync pulse replaces a step pulse, and a step
pulse never starts while any light is running. At most 128 circuits are lit. When more could be,
the places are shared out over the destination storeys, round by round (every storey's strongest,
then every storey's second, and so on), and not given to the 128 brightest of the whole model,
which on a checkpoint with weaker upper storeys would all lie in the lower ones. With a selection
the light is the selection's own circuits, brightest first. A flash keeps at most 48 circuits that
entered, 32 that rose, 16 that fell and 16 that left; each of these caps is shared out over the
storeys in the same way. What a flash will not light is left out **before** the caps are shared out:
circuits outside the *Layer Window* or the selection, and rises under a tenth of the largest rise.
So a small rise never takes the place of one that would be lit, and with one storey selected the
whole of each cap goes to that storey. The sync pulse's 16 + 16 are taken inside the window or the
selection in the same way. Brightness is not rescaled: within its kind it is still measured against
the largest change in the whole model.
A score that **rose** is always the same orange-red, whatever the kind of circuit, so it cannot be
confused with the warm white of a circuit that entered. The *⚡ Pulse* button replays the wave only.

If the link is lost, nothing pulses: a pulse needs an answered poll, a running pulse goes out, and
the first answered poll afterwards is a new baseline and not a step. A flash is measured from
snapshots and does not depend on the link.

**Cost.** Every light ends by itself, after the same time at every *Ambient speed*. A flash and a
sync pulse are motion that ends by itself (§2.12): every display frame in a focused window, then the
page is `idle` again. A step pulse with nothing else moving is drawn by a timer at 30 frames per
second (readout `≤30 fps`), about 18 frames, so a fast display does not multiply its cost; if
something else is moving it is drawn on those frames. With training running and the window in use,
a step pulse on each 2.5 s poll means the page draws for about a quarter of the time instead of not
at all; switch the toggle off to get that back. *Auto* quality never measures a step pulse
(timer-paced frames are not measured); a 1.4 s flash can fill a measured second, and that second is
a real run of display-rate frames. On a renderer below 20 frames per second a light takes longer
than its nominal time, because one frame advances it by 0.05 s at most; the number of frames stays
bounded. The buffers are allocated once and written only when a light starts; while it runs, one
shader uniform moves it.

| Situation | Flash | Step pulse | Sync pulse |
|---|---|---|---|
| Focused window, or the pointer or keyboard used in the last 1.5 s | moves, every display frame | moves, 30 frames per second | moves, every display frame |
| Unfocused window, *Ambient frame rate* 6 to 60 | moves at that rate (12 fps at least) | moves | moves |
| Unfocused window, *Ambient frame rate* *Off* | still | not shown | still |
| `prefers-reduced-motion` | still | not shown | still |
| Tab hidden, or the toggle off | not shown | not shown | not shown |

A **still** light is one highlight with no travel: one frame draws it, a single timer takes it down
1.6 s later with one more frame, and no frame is drawn in between (the readout says `idle`).

*Ambient speed* (§2.12) does not change the lights. *Density & Filters → Change Light Intensity*
(0.25× to 2×) scales their brightness only. Both settings are stored in the browser:

| Setting | `localStorage` key | Stored as |
|---|---|---|
| *Light Up Changes* | `orrery.neuralMap.lightChanges` | `on`, `off` (anything else: on) |
| *Change Light Intensity* | `orrery.neuralMap.lightIntensity` | the number, e.g. `1.5` |

### 2.14 Brain ↔ Model

The *🧠 Brain ↔ Model* button in the top bar opens a table that sets parts of a brain beside parts of this
model. It compares mechanisms. Nothing in it measures thoughts or feelings. The full comparison, with the
reasons behind each rating, is in [BRAIN.md](BRAIN.md); the panel keeps to one line a side.

Each row has a brain side, a model side, a fit badge and, where the page has one, this model's own value:

| Badge | Meaning |
|---|---|
| partial fit | the same role, but the mechanism differs in ways that matter |
| loose fit | a shared word or a shared idea, little else |

No row is rated a close fit. The ratings are the ones in [BRAIN.md](BRAIN.md), and a test pins them row by
row: connection strength, signal propagation, learning, what learning leaves behind, internal state, scale,
memory, excitation and inhibition, and unused capacity are partial; information carrier, physical
substrate, energy, neuromodulation and development are loose. The memory row merges BRAIN.md's long-term
memory (partial) and working memory (loose).

| Row | *Here, now* shows | Source | *Show me* |
|---|---|---|---|
| Information carrier | hidden size | model config in the snapshot | |
| Connection strength | weight norms of the selected head or storey | measured from weights | *Energy* lens, circuits on |
| Signal propagation | number of layers | model config in the snapshot | opens prompt mode (§2.10) |
| Learning | step, loss and phase | telemetry (`/api/live`) | puts the focus on the top-bar readout |
| What learning leaves behind | the snapshot's mean ΔW and what it is measured against | measured from weights | *Plasticity* lens, and replays the change light (§2.13) |
| Internal state | whether prompt mode has a run loaded | activations for one prompt | opens prompt mode |
| Physical substrate | GPU name and load | telemetry | |
| Scale | parameter count and MLP units | model config in the snapshot | |
| Energy | GPU power draw | telemetry | |
| Memory | training context window | run configuration (§2.11) | |
| Excitation and inhibition | no live value | | |
| Neuromodulation | learning-rate multiplier | telemetry | |
| Development | schedule phase | telemetry | |
| Unused capacity | never-seen and weak token counts | under-trained scan (§2.11) | opens *Training signals → Under-trained tokens* |

A value the page does not have is shown as “—”: before the first poll, while the link is lost, on the
first snapshot (no ΔW), with nothing selected, or when prompt mode or the overlays did not load. Nothing is
estimated. During cloud training the substrate row names the cloud GPU and the energy row stays “—”,
because the cloud job does not report power and the local card is not the one training.

The brain figures (about 86 billion neurons, about 10<sup>14</sup> to 10<sup>15</sup> synapses, about 20 W) are fixed text;
their sources are in [BRAIN.md](BRAIN.md). In the page that file is named as a path, not linked: the page
loads nothing from another origin.

**Keyboard.** The panel is a modal dialog like *Architecture*: focus moves into it, Tab stays inside, Esc or
*Close* closes it and focus returns to the button. Opening one of the two dialogs closes the other. The
badges say their fit in words.

**Cost.** The panel's own code is DOM work and asks for no frame. Values update on the existing live poll
while the panel is open, with no timer of its own, and a poll draws nothing. Opening, closing and
*Show me* cost at most one frame per click: the page draws one frame for any click or key press outside a
text field (§2.12), and a *Show me* that changes the scene shares that frame. The change-light replay then
runs its usual bounded burst (§2.13), or a held highlight under reduced motion. When nothing lights, a
toast gives the reason: *Light Up Changes* is off, *Inter-Layer Circuits* are hidden, the snapshot has no
earlier one loaded to compare with, or no circuit in the layer window or selection changed enough.

### 2.15 Top bar fit

The top bar never cuts a value off. The page measures the bar and, while something would overflow, steps
through the states below in order and stops at the first one that fits. A wider window takes the steps
back in reverse. Which state a window gets depends on what the bar holds (the number of buttons, the
length of the strings), not on fixed widths; the widths below are for the local 2-GPU strings with the
*Prompt* and *Training signals* buttons present.

| Step | What changes | Seen at about |
|---|---|---|
| 0 | Nothing: the full bar | 1750 px and wider |
| 1 | Smaller gaps and paddings; the architecture sub-line under the title goes | 1600-1700 px |
| 2 | *Pulse / Sync Wave*, *Rescan* and *HUD* move under a **⋯ More** menu | 1366-1500 px |
| 3 | The remaining buttons show their icon only. The label stays as the button's accessible name and the tooltip says what it does | 1100-1300 px |
| 4 | The last pill loses its secondary part (GPU temperature; cloud tokens of the burst), and a **▾** button appears after the pills | below 1100 px, or with long strings |
| 5 | The title is *ORRERY 1B* | |
| 6-9 | Whole pills leave the bar, least important first: main GPU (or HF burst), DiLoCo (or HF cloud spend), committed tokens, loss / BPB. Step and tok/s stay. The button reads **+N ▾** | below about 1000 px |
| 10 | Last resort: the title may end in an ellipsis | below about 500 px |

- **⋯ More** is a menu button: Enter, Space, a click or ↓ open it on the first item (↑ on the last), ↑ ↓
  Home End move inside it, Esc closes it and returns the focus to the button, Tab closes it and moves on.
  Choosing an item runs it and closes the menu. The three buttons do not move in the page; in a wide bar
  they are ordinary buttons.
- **▾** opens a pop-up with all five stats, unshortened, each with its long form (the text of the pill's
  tooltip); stats that are not in the bar are marked. Hover or focus opens it as a preview, which closes
  when the pointer has left both the button and the pop-up (after 250 ms, the time to cross from one to
  the other; at once when it leaves the bar) or when the focus leaves. A click pins it: it then stays
  until the button is clicked again, Esc, a press anywhere else, or the focus leaving. Esc closes it
  either way; a pinned or focused pop-up takes the key, while one the pointer merely opened in passing
  lets the same Esc through to the page (a dialog, the selection). So every value is either in the bar
  or one hover away.
- **Compact header** (Render Quality) keeps the bar at step 3 at every width; a narrow window still goes
  further. The choice is stored in `localStorage` (`orrery.neuralMap.compactHeader`).
- All of this is DOM work driven by one `ResizeObserver` on the bar and its button row, plus a check after
  a telemetry poll whose strings changed length. It starts no timer and asks for no 3-D frame (§2.12): a
  window resize draws the one frame it always drew, and a key press or click draws the page's usual one
  frame for any input.

### 2.16 Scene labels never cover each other

The labels drawn in the 3-D scene keep one size on screen, so at some camera poses two of them used to
land on the same pixels. They are now settled once in every drawn frame, after everything that follows
the camera has its place and before the scene is rendered. It costs no frame of its own (§2.12).

| Label | Rule |
|---|---|
| Storey labels `L0`-`L19` | **Smaller before fewer.** Where the storeys project closer together than one label is high, the whole column shrinks first, in steps of 5 %, down to 65 % of its size (17 px high at 1700 × 960), and only below that are labels hidden. One camera step out from the default view the storeys are 25 px apart and a label is 26 px high: that used to hide every other label, and now draws all twenty 5 % smaller. Measured with `tools/label_survey.mjs` at 1700 × 960 and 1920 × 1080: all 20 labels in each of 192 poses (every 30° of azimuth, elevation 0 to 30°, 0.85 to 1.2 times the default distance), against 72 of 192 before; far views (1.45 times and more) still thin to as few as 10. Thinned where two would still overprint, as before: the selected and the hovered storey first, then `L0` and `L19`, then the rest from `L0` up wherever one still has room. Two labels may now come as close as their boxes allow (the old rule kept 8% more, which hid `L1` and `L3` in the default view while every storey above them was shown). A storey outside the layer window has no label and takes no room. One place decides: before, the layer-window code and the thinning each set the label's visibility, and whichever ran in the last drawn frame won |
| Under-trained token count (*65 never seen in training · 6 weak*) | A floating label on a leader line. Its home is above its cluster on the embedding base. When it would cover a storey label, a caption, the mask plate or a logit-lens row there, it takes the nearest spot where it covers none, inside the part of the view no panel covers, and the leader line follows. It keeps a spot while that spot stays free, and returns home as soon as home is free |
| Under-trained count badge (*71*) | Takes the label's place while something is selected, and in plan views. It is part of the same layout (a floating label without a line): on `L0`/`L1`, a caption or a logit-lens row it steps aside, by a few of its own widths at most. When its home is off the view or under a panel and no free spot is in view, it stays home and is not pulled into view on top of a label |
| Attention-mask plate | Stands on the right of the *token embedding* caption. When a logit-lens row of prompt mode would touch it, it goes to the caption's left, and from there below any label it would still touch |
| Logit-lens rows (prompt mode) | Thinned as before. A row that would run into a caption is not drawn; the panel's table has every row |

`window.__orreryCam.labelRects()` (§2.8) reports the result (with `labelScale`, the size of the storey
labels against their full size, and `gap`, the height of a label as drawn), which is how the layout is
checked in a browser. A frame drawn through the hook (`setView`, `select`, `setSnapshot`, …) settles the
labels and runs prompt mode's per-frame placement exactly like a frame of the page, so what the hook
reports is what a user sees.

**Checking it.** The node suite runs `placeLabels()`, `settleLabels()`, `renderOnce()` and `labelRects()`
themselves against a pinhole camera and plain objects in place of the sprites
(`neural_map_frontend.test.mjs`, "label layout, run"). The browser survey is kept in the repository and
is not part of the default test run:

```console
python orrery-zero/ops/neural_map/tools/label_survey_server.py --run-dir <run dir> --port 18941
chrome --headless=new --remote-debugging-port=19441 --enable-gpu --use-angle=d3d11 --user-data-dir=<scratch dir> about:blank
node orrery-zero/ops/neural_map/tools/label_survey.mjs http://127.0.0.1:18941 19441 <out dir> --shots
```

`label_survey_server.py` is a stand-in for the viewer's server: it serves the page from the checkout and
real snapshots read-only, loads no model and starts no extraction. `label_survey.mjs` orbits the camera
(288 poses per window size, once with nothing selected and once with a storey selected), counts the storey labels
shown and the pairs of shown scene labels whose rectangles overlap, writes `label_survey.json`, and
exits 1 on any overlap or on a thinned column inside the normal range.

Two related panel fixes. The prompt panel's **Checkpoint** select has a line of its own, so the label
`<name> · <tokens> · val <loss>` is not cut off, and its tooltip repeats the label. The left dock's
scrollbar thumb is wider and brighter, and the dock's last 24 px fade out while there is more below.

---

## 3. `relay_watch.py`

A read-only console watcher that prints one line per event for the HF relay and/or the local run
(module docstring of `orrery-zero/ops/relay_watch.py`). It never writes to the files it reads, never contacts Hugging
Face and never touches a GPU.

| Mode | Reads | Events |
|---|---|---|
| cloud | `cloud_relay/cloud_status.json`, `chain_log.jsonl`, `hf_job_live.log` | `STAGE` change, new `EVAL`, `STALE` poller (status older than `--stale-min`), `STALL` (tokens flat for `--stall-min` while running), `LOSS` anomaly (NaN/inf or above `--loss-ceiling`), `BUDGET` over cap, new `CHAIN` entries, `LOG` error lines (Traceback, Error, OOM, nan, inf, Killed, FAILED, Exception) |
| local | `metrics.jsonl`; tails `coordinator_live.log` and `worker_*_live.log` (UTF-8, or the UTF-16 written by PowerShell's `Tee`) | prefixed `LOCAL`: `RUN_START`, `EVAL`, milestone `SAVE`, `ABORT`, loss or grad-norm anomaly, `STALL`, log errors |

CLI (`main` in `relay_watch.py`):

```console
python -u orrery-zero/ops/relay_watch.py --run-dir "$ORRERY_RUN_DIR"            # auto: whichever sources exist
python -u orrery-zero/ops/relay_watch.py --run-dir "$ORRERY_RUN_DIR" --mode local
python -u orrery-zero/ops/relay_watch.py --once                                  # print status line(s) and exit
```

| Flag | Default |
|---|---|
| `--run-dir` | `$ORRERY_RUN_DIR`, else the current directory |
| `--interval` | 60 s between polls |
| `--stale-min` / `--stall-min` | 15 / 25 minutes |
| `--loss-ceiling` | 3.0 |
| `--heartbeat-min` | 0 (off); otherwise also print a status line this often |
| `--mode` | `auto` (also `cloud`, `local`, `both`) |
| `--once` | print the status and exit |

Silence means nothing changed.

> **In plain words.** `relay_watch` is a smoke alarm for the training run: it stays quiet while things
> are normal and prints a line when something changes or looks wrong, such as the cloud job stopping,
> the loss jumping, or the budget being exceeded.

---

## 4. Regenerating the README media

The charts and screenshots in [`docs/media/`](media/) are produced by two scripts in
`orrery-zero/ops/readme_media/`.

### 4.1 Charts: `make_charts.py`

```console
python orrery-zero/ops/readme_media/make_charts.py "$ORRERY_RUN_DIR" docs/media
```

It reads
`metrics.jsonl`, `cloud_relay/cloud_metrics.jsonl` and `neural_map/snapshots/` and writes:

| Output | Content |
|---|---|
| `training_loss_{light,dark}.svg`, `training_loss.csv` | train CE loss against tokens; local tokens interpolated between DiLoCo sync records; rolling medians (41 local, 61 cloud points); hand-off marker |
| `validation_bpb_{light,dark}.svg`, `validation_bpb.csv` | val_bpb per slice, labelled with the last value |
| `qhead_rank_{light,dark}.svg`, `value_lambda_{light,dark}.svg`, `layer_dynamics.csv` | per-layer, per-snapshot heat maps of mean Q-head `rk` and of $\lambda = 1 - $ `value_resid_gain` |

The hand-off step (`HANDOFF_STEP`) is read from `cloud_relay/handoff_receipt.json` in the run
directory. Snapshots are de-duplicated by step, keeping the export when a live state and an export share
a step (the step-12,600 hand-off export and `pt_step_0012600` hold the same weights), so the heat maps
have 28 columns for 29 snapshots.

### 4.2 Screenshots: `capture_viewers.mjs`

```console
node orrery-zero/ops/readme_media/capture_viewers.mjs <cdpPort> <outDir> [all|cathedral|command]
python orrery-zero/ops/readme_media/assemble_media.py <outDir> docs/media [all|cathedral|command]
```

Requirements: both viewers running on `127.0.0.1:8789` and `127.0.0.1:8788`; a Chromium-based browser
started with `--remote-debugging-port=<cdpPort>`; a Node.js version with global `fetch` and
`WebSocket`. The script drives the browser over the DevTools protocol at 1600 × 1000, uses only GET
requests (it logs any non-GET request it observes), and drives the Neural Cathedral through
`window.__orreryCam`.

It writes PNG files: `cathedral_ui_overview`, `cathedral_ui_inspect_L13` (L13, Q head 15),
`cathedral_hero`, `cathedral_top`, `cathedral_inside_spine`, `cathedral_storeys_L10_L14`,
`cathedral_lens_{energy,cos,depth,plasticity}`, `evo_{plasticity,energy}_<tokens>B` (the snapshots
nearest 0.12, 0.5, 1.0, 1.5 and 2.0 B tokens plus the latest, in one fixed pose), `command_center_full`,
`command_center_top`, one `cc_*` crop per Command Center panel, and `evolution_meta.json` /
`command_center_rects.json`. Before each Command Center capture it replaces any 24-character hex string
(an HF job id) in the page text with `‹job id›`, so the committed images carry no job identifiers.

`assemble_media.py` (needs Pillow) turns those PNGs into the JPEG files in `docs/media/`: single shots
capped at 1600 px wide, the four-lens composite, the two six-frame evolution strips, and the renamed
Command Center panel crops. The optional third argument limits either script to one viewer.

---

## 5. Tests

```console
python -m pytest -q orrery/tests/test_ops_cloud_viewers.py orrery/tests/test_relay_watch.py \
    orrery/tests/test_dashboard_frontend.py orrery/tests/test_neural_map_frontend.py \
    orrery/tests/test_ops_snapshot_identity.py orrery/tests/test_ops_progress_freshness.py \
    orrery/tests/test_neural_map_edge_deltas.py orrery/tests/test_neural_map_overlays.py \
    orrery/tests/test_neural_map_prompt_mode.py
```

Both `*_frontend` tests run `node --test orrery/tests/js/*.mjs`; a missing `node` is a failure, not a
skip. The Neural Map test also runs the extractor on small random CPU tensors in a child process.
`test_ops_cloud_viewers.py` covers the viewers, the HF cloud bridge, security and path hygiene.
`test_ops_snapshot_identity.py` pulls snapshots from an in-memory Hub whose pointer moves between reads,
`test_ops_progress_freshness.py` drives the bridge with a fake job backend and a test clock, and
`test_neural_map_edge_deltas.py` runs `sync_all` on a 4-layer toy model. `test_neural_map_overlays.py`
covers §2.11 with synthetic tensors: the schedule against `train_lm.LRSchedule`, the under-trained scan
against `eval/undertrained_tokens.py`, the optimizer mapping and row gains against a real
`HybridMuonAdamW` stepped on a tiny module, what the row gain is and is not on a Newton–Schulz tall block,
the cloud relay's separate config, the logged FP8 switch, the sidecar redo rule, a schema-accurate receipt fixture, the overlay routes, and
`node --test orrery/tests/js/neural_map_overlays.test.mjs`.
`test_neural_map_prompt_mode.py` traces a 3-layer random model (shapes, last logit-lens row = the model's
logits, activations and attention against a manual forward, the document mask), drives the engine's
limits (token cap, one run at a time, low RAM, idle unload), starts the real HTTP handler on a loopback
port, and runs `node --test` on `prompt_mode.test.mjs`, `prompt_mode_page.test.mjs` and
`prompt_mode_compare.test.mjs`. For Compare checkpoints it writes five tiny random checkpoints (three
seeds, one rigged to pass, one without a receipt) and checks the probe against `trace` and the logit
lens, ties and non-finite lens streams, the training order, that no model is alive when the next is
loaded, each scoring rule, the wildcard matcher (its semantics, an independent oracle on random cases, worst-case time, and that no regular-expression module is imported or called), the 400s with the run lock held, per-checkpoint errors, cancel, the cache, and the
lock against a normal run. No test loads a real checkpoint. None of them uses the network.
