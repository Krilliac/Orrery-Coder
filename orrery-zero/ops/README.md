# Orrery Ops — Live Web Viewers, Milestone Exporter & HF Cloud Relay

Portable, CPU-only (`CUDA_VISIBLE_DEVICES=-1`, `0 MB` local GPU VRAM) operational tools for monitoring and exporting Orrery 1B training runs across both local 2-GPU DiLoCo and Hugging Face Jobs cloud GPU bursts:

- **`dashboard/` (`:8788` Orrery Command Center):** Localhost-only (`127.0.0.1`) control & telemetry dashboard with CSRF-protected POST controls, secret-scrubbed log tails, CPU-only Model Playground, and **`hf_cloud_bridge.py`** for live HF Jobs GPU monitoring (`HfApi.inspect_job` + `fetch_job_logs` + remote `latest.json`, budget tracker, gold HF continuation curve, and 1-click snapshot pull to the 3D Neural Map).
- **`neural_map/` (`:8789` 3D Live Neural Map):** Real-weight Three.js telemetry viewer (112,640 SwiGLU neurons, 320Q/80KV GQA heads, value-residual skip core, inter-layer circuits, 3D PCA token embeddings) with CPU mmap `extractor.py` supporting local `.pt` / HF `.safetensors` exports AND pulled HF Cloud checkpoints (`*.B · HF`). Pass `--run-dir <path>` so snapshots live under `<run_dir>/neural_map/snapshots/` (never inside the git repo). Vendor Three.js r160+ (`three.module.min.js` and `OrbitControls.js`) into `<run_dir>/neural_map/vendor/` (or `neural_map/vendor/`) before opening the 3D scene offline.
- **`checkpoint_pipeline.py`:** CPU-only `.pt` → HF safetensors + GGUF export, faithful CPU `OrreryForCausalLM` + optional value-residual `sonder-infer` smoke verification, and fail-closed `private=True` HF stage upload (`HF_HUB_DISABLE_XET=1`).
- **`stage1_cloud_relay.py`:** Dry-run-by-default HF Jobs Stage 1 relay burst launcher and fail-closed sequential burst supervisor (strict cumulative USD spend cap, `--staging-family` single-family pretrain reuse, automatic `active_relay.json` updates for `:8788` and `:8789`).

All host-specific paths are configured via CLI flags or environment variables (`ORRERY_RUN_DIR`, `ORRERY_TOK_DIR`, `ORRERY_REPO_ROOT`, `ORRERY_HF_REPO`, `ORRERY_HF_NAMESPACE`, `ORRERY_NODE1_SSH_HOST`, `ORRERY_NODE1_WORK_DIR`, `ORRERY_SONDER_INFER_BIN`).

## Cloud→local hand-back

When the relay ends, bring the run home with `python -m orrery.handback_cloud_to_local` (full description: [docs/TRAINING.md §5.4](../../docs/TRAINING.md#54-cloudlocal-hand-back)):

```text
python -m orrery.handback_cloud_to_local --run-dir $ORRERY_RUN_DIR     --cloud-state <mirrored .../state/step_NNNNNN/training_state.pt>     --out-dir $ORRERY_RUN_DIR/runs/<new-run-id> --run-id <new-run-id>
# check handback_receipt.json, then re-run with --write-latest (backs up latest.json first)
```

- **Kept from the cloud:** the weights (verified names, shapes, dtypes, tying) and the inner optimizer moments, when the optimizer matches (otherwise the inner optimizer starts fresh; the receipt says which and why).
- **Reset:** DiLoCo outer momentum (zeroed) and outer error feedback (cleared); the coordinator version is bumped.
- **Position:** `global_tokens_seen` = hand-off global tokens + cloud tokens; step = hand-off step + cloud steps.
- **Data:** the local loader resumes at the hand-off cursor. The cloud's cursor belongs to another data family and is dropped, so documents the cloud saw can repeat locally (the receipt quantifies it).
- **Without a complete cloud training state:** `--cloud-hf-dir <export> --cloud-tokens N` (weights only, fresh inner optimizer). Alternatively, resume the export directly with `train_lm --resume <export> --resume-global-tokens N` so the LR schedule continues at N.
- **Phase records:** the receipt and `run.json` record the transition as phases (`local_diloco` → `cloud_single` → `handback`). They cover parent identity and hashes, the HF revision, the source commit, token offsets, per-mode tokens per step, the optimizer policy, the LR and precision boundaries in global tokens, and the data position.
- **Guard:** with `cloud_relay/handoff_receipt.json` present, the trainer refuses (exit 78; the supervisor stops) to resume any local state that verified cloud bursts (`chain_log.jsonl` `burst_verified`, mirrored `meta.json`) have trained past. `--ignore-cloud-ahead` overrides it and discards the cloud tokens.

### Unattended: `handback_after_relay.py`

`orrery-zero/ops/handback_after_relay.py` runs the whole hand-back when the relay chain ends. Every step fails closed, and it logs one JSON line per step to `<run_dir>/handback_after_relay.jsonl`. The steps:

1. Wait until `chain_log.jsonl` shows the last burst `job_terminal` COMPLETED + `burst_verified` + `chain_complete`/`budget_complete`, with no chain process alive and HF `inspect_job` agreeing.
2. Resolve the checkpoint repo's current commit sha, then download its `latest.json` and the state that file names, both from that one revision, and verify the step, size and SHA-256. The repo and namespace come from `active_relay.json`; the revision is recorded in the receipt's phase record.
3. Convert into `runs/<new id>`.
4. Run `check-resume` with the coordinator's own `$Py`/`$Repo`/`$Data`/`$Tok` from `launch_coordinator.ps1`. Then run the trainer itself with that script's exact `$childArgs` and `$env:` settings plus `--resume-state <new state> --resume-check-only`. This runs the guard and the run_config comparison (`_check_resume`) and writes nothing. The wrapper then hard-links the hand-off parent state into the new run directory as `milestone-handback-parent-step*.pt`.
5. Check that no trainer runs and that `latest.json` is unchanged and passes the guard, then back up and point `latest.json`.
6. Launch `launch_coordinator.ps1` and confirm the first resumed step in `metrics.jsonl`.
7. The Node1 worker: by default the wrapper prints the command and exits 8. With `--node1-launch cim --node1-ssh-host <alias>`, it runs a read-only probe, then `Invoke-CimMethod Win32_Process Create` over SSH. The worker is created by WMI outside the SSH session, so it survives the session ending, and its output goes to `worker_handback_<utc>.log` in Node1's `$Out`. The wrapper waits for a `diloco_sync` with `remote_participated`.

```text
# rehearsal: waits, downloads, converts into <run_dir>/handback_dryrun/<id>, checks; no latest.json change, no launch
python orrery-zero/ops/handback_after_relay.py --run-dir $ORRERY_RUN_DIR --dry-run
# the real thing (refuses until launch_coordinator.ps1's $Repo has this branch merged)
python orrery-zero/ops/handback_after_relay.py --run-dir $ORRERY_RUN_DIR   # add --node1-launch cim --node1-ssh-host <alias> to start Node1 too
```

Exit codes:

| Code | Meaning |
|---|---|
| 0 | Done |
| 2 | Refused / chain not clean |
| 3 | Wait timed out (`--max-wait-hours`, default 18) |
| 4 | Download or pointer check |
| 5 | Conversion |
| 6 | Resume check |
| 7 | Coordinator launch unconfirmed |
| 8 | Coordinator up, start the Node1 worker by hand |
| 9 | Inner optimizer could not be carried from the cloud state (the converter runs with `--inner-optimizer carry`) |

Notes:

- `launch_node1_worker.ps1` runs on Node1 itself (its paths are Node1's). Without `--node1-remote-script`, `--node1-launch cim` sends the run directory's copy inline over stdin. The create command line is about 6.7 k characters, under the Win32 limit of 32,767.
- The coordinator launch uses `--prune-parent-states 2`, which would delete the hand-off run's `state.step000012600.pt` as an ancestor rolling state. The hard link `milestone-handback-parent-step000012600.pt` in the hand-back run directory keeps that data; milestones are never pruned.

## Known issues (ledger)

| Date | Component | Issue | Status |
|---|---|---|---|
| 2026-12-10 | `dashboard/hf_cloud_bridge.py` snapshot pull | Pulled `hf_step_*` snapshots were labelled with the newest cloud eval at pull time instead of the eval at the checkpoint's own step (e.g. `hf_step_0013426`, cloud step 826, carried the step-1000 eval). | Fixed in the repository (`eval_at_or_before`); the live dashboard keeps the old behaviour until its next restart, and snapshots already pulled keep their old labels. |
| 2026-12-10 | `dashboard/hf_cloud_bridge.py` snapshot pull | The remote `latest.json` pointer's `tokens_seen` runs ahead of its `step`: `hf_step_0013426` (weights `state/step_000826`) recorded 233,570,304 tokens = 891 × 262,144 (+17.0 M, +0.7 %); `hf_step_0012742` (cloud step 142) recorded 87,293,952 = 333 × 262,144 (+50 M, +2.2 %). The training log's cloud tokens are always exactly cloud_step × 262,144, so `step` (which also names the weight file) is the reliable field. | Fixed in the repository: cloud tokens are now derived from the checkpoint step. Snapshots already pulled keep their old token counts. |
| 2026-12-10 | `neural_map/extractor.py` | Hard-coded special-token names did not match tokenizer `tok32k_ml_v2` (ids 6-14 wrong names; ids 4, 5 and 15 in the wrong bracket style; ids 20-39 missing). | Fixed: the checkpoint's `tokenizer.json` names take precedence; fallback table corrected. Existing snapshots keep the old labels until re-extracted. |
| 2026-12-10 | `dashboard/hf_cloud_bridge.py` snapshot pull | A pull read `latest.json` and the weights in separate unpinned calls and could take the root `model.safetensors` without tying it to the pointer; no hash was checked. A stale root export, or a pointer that moved during the pull, gave a snapshot labelled with one step and holding another step's weights. Not known to have happened to a stored snapshot. | Fixed in the repository: one resolved Hub revision per pull, weights from the pointer's path, SHA-256 verified, binding recorded in `meta.json` ([VIEWERS.md §1.3](../../docs/VIEWERS.md)). Snapshots pulled earlier are reported as `identity: incomplete` and are not rewritten. Live viewers keep the old behaviour until restarted. |
| 2026-12-10 | `dashboard/hf_cloud_bridge.py`, `dashboard/server.py` | After an HF API failure the bridge fell back to its cached log but stamped a fresh `polled_utc`, and the dashboard used that poll time as `last_train_utc`; ETAs were extrapolated from an old rate. | Fixed in the repository: separate `last_poll_at` / `last_backend_success_at` / `last_step_advanced_at` / checkpoint / eval times, `progress_status`, ETAs suspended without fresh progress. Local 2-GPU mode is unchanged. Live viewers keep the old behaviour until restarted. |
| 2026-12-10 | `neural_map/extractor.py`, `neural_map/index.html` | A circuit absent from the previous snapshot's retained top-K had its prior score defaulted to its current score, so newly selected edges read as a change of 0. | Fixed in the repository: such edges are `untracked` and excluded from the delta mean and the growing view; new snapshots store the full edge table (`<id>.edges.f32`). Existing snapshots have no table (no backfill without `--force`); their `ds` fields are corrected on the next sync. |
| 2026-12-10 | Cloud→local hand-back (`train_lm`, coordinator resume) | No path from the cloud relay back to the local coordinator: the cloud's single-GPU `training_state.pt` is not a coordinator state; a weights-only `--resume <HF export>` restarted the LR schedule (and warmup) at token 0; a supervisor restart (`--resume-state latest`) would silently resume the step-12,600 hand-off state and discard the cloud tokens. | Fixed on this branch (`feat/cloud-handback`): `orrery.handback_cloud_to_local` converter + receipt, `--resume-global-tokens` / `--resume-rewarmup-steps`, cloud-ahead guard (exit 78, `--ignore-cloud-ahead`), unattended `handback_after_relay.py`. Merged to main (4fd5f13); `handback_after_relay.py` armed against the live run, waiting for the relay to end. |
| 2026-12-10 | `handback_after_relay.py` process query | The first unattended start refused with `process_query_failed`: the PowerShell process list is decoded as JSON with `strict=True`, and some command lines on the machine contain control characters ("Invalid control character"). | Fixed (c31e66e): UTF-8 console output, `json.loads(..., strict=False)`, regression test; wrapper relaunched. |
| 2026-12-10 | CI workflow (`.github/workflows/tests.yml`, PR #1) | First runs: the matrix `include` entries overwrote `shard`, so only the last shard ran; a shallow clone broke git-dependent tests; 33 Windows failures from the runner's 8.3 short TEMP path (`RUNNER~1`) vs resolved long paths; then 34 Linux/Windows portability failures. | Fixed before merge (805fd2c): `shard` as a matrix dimension, `fetch-depth: 0`, `TEMP`/`TMP` = `$RUNNER_TEMP`, `realpath` in fixtures; four real portability bugs fixed (dashboard run-dir regex on POSIX, hard-link temp left by `os.replace`, bash-only flags given to `sh`, lone-surrogate name in the tool sandbox); Windows-only tests marked `skipif`. Final run: all 13 jobs green with real counts. |
| 2026-12-10 | `eval/multilang` executors on Linux | C# and PowerShell programs fail to start under the POSIX `RLIMIT_AS` budget (`GC heap initialization failed 0x8007000E`). | Open: `xfail(strict=True)` on POSIX for cs/ps1 cases; fixing needs a decision on exempting .NET from the address-space limit. |
| 2026-12-10 | `test_real_sigterm_during_the_final_flush_still_restores_the_receipt` | POSIX-only test, apparently never run on POSIX before: after one failed release commit and SIGTERM during back-off the worker makes no second attempt (1 vs expected 2). | Open: `xfail(strict=True)`; either the test count or the stop-at-once rule is wrong. |
| 2026-12-10 | `test_provenance_guard::test_audit_repo_prep_scripts_reports_zero_unguarded_scripts` | Reports `fetch_stage2_sources.py` (selfossinstruct) and `fetch_stage2_v2_upgrades.py` (magicoder) as unguarded model-generated prep scripts. Fails on main independent of recent merges. | Open. |
| 2026-12-10 | `test_zerogpu_bench` (two multiprocessing tests) | `_queue.Empty` / empty burst log during a 43-minute full-suite run on a loaded machine; both pass when rerun alone. | Open: timing-sensitive under load (flaky). |
| 2026-12-10 | Quality baseline path redaction (`orrery/artifact_paths.py`) | Four review rounds: segment redaction leaked user names; whole-string blanking then over-redacted repo-relative paths; lookbehind and UNC rules let flag-prefixed and digit-host paths through; word-boundary user-name matching let glued forms (`name2`) through. | Fixed before merge (0f4ca88): fail-closed whole-string blanking, real user name matched as a substring, stock account names on word boundaries, committed-files identity test over 17,383 strings. Known limits in `docs/EVALUATION.md`. |
| 2026-12-10 | `handback_after_relay.py` process query | Second unattended start (20:01Z) refused with `process_query_failed` (code 2): the PowerShell process-list command itself failed once. | Fixed: the process query is retried (main 5c6ce2d); wrapper relaunched and stayed armed until the relay ended. |
| 2026-12-11 | `handback_after_relay.py` coordinator launch | At the hand-back (00:32Z) the wrapper refused with `coordinator_launcher_exited` (code 7, rc 0): it started `powershell.exe` with `DETACHED_PROCESS`, under which PowerShell exits 0 without running the launch script. The conversion and `latest.json` update had succeeded. | Fixed (401738b, merged fcb9836): `CREATE_NEW_PROCESS_GROUP \| CREATE_NO_WINDOW`, also in `dashboard/server.py`; RED→GREEN test. The coordinator was launched by hand from the converted state (step 24,431, 5,325,586,432 tokens) and Node1 rejoined. |
| 2026-12-10 | Cloud relay evals (HF bursts) | Isolated val-BPB spikes on the cloud side: step 23,200 at 0.799, 23,600 at 1.010, 24,400 at 0.872, against 0.67–0.69 at the neighbouring evals; the next eval each time was back in range, and the first local eval after the hand-back (24,500) was 0.662, the best so far. | Open: not explained (single-eval outliers, training loss unaffected). Watch for a repeat on the local run. |
| 2026-12-10 | GCP data gate (`gate-a-0`) | The phase-A VM first ran with 1 worker (21:24Z) instead of 15; restarted at 21:48Z with 15. The VM is also STANDARD provisioning with no `max-run-duration`, against the intended spot + run-time cap (about $1.10/h for n2-highmem-16). | Worker count: fixed by the restart, cause not found. Pricing/cap: open for the next gate run; this run is watched and deleted by hand at `vm/0.DONE`. |
| 2026-12-10 | Quality-baseline GCP runner (`ops/gcp/qb_*`) | Security review failed the first version (blocking items B1–B5, including a network-isolation gap) and needed further rounds before merge. | Fixed before merge (03cbe79): resumable upload sessions, per-checkpoint isolation, signed URLs removed from metadata after the VM opens its sessions; signer service account limited to `objects/qb/` by IAM conditions. |
| 2026-12-11 | Quality-baseline VM, first real run `qb1210a` | Failed closed at the isolation check: "no X-Goog-Signature": `gcloud storage sign-url` emits lowercase `x-goog-*` query keys and the VM matched the key case-sensitively. About 4 minutes, about $0.05. | Fixed (71d6b40, merged 4024ebc): case-insensitive lookup, RED→GREEN on the WSL root test; rerun as `qb1210b` passed the isolation check. |
| 2026-12-11 | Local coordinator, GPU memory | At batch 2 × 32 the trainer reserved 12.96 GB of 16.3 GB (1.6 GB free) and the desktop became unresponsive. | Fixed: batch 1 × 64 (same tokens per step), resumed once with `--allow-resume-mismatch` (flag removed again); 12.1 GB used, 2.7–4.3 GB free, about 10.5k tok/s (was about 11k). The power cap was declined (the card's minimum is 250 W). |
| 2026-12-11 | Local coordinator crash | Access violation `0xC0000005` inside `c10::alloc_cpu` (a CPU allocation in a compiled graph) after 31 minutes at batch 1 × 64; the supervisor restarted from step 24,756 (about 124 steps lost). | Open: likely RAM/commit pressure (a 300 MB browser profile was being parsed in Python at the time); not proven. Watch for a repeat. |
