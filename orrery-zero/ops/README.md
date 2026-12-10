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
- **Guard:** with `cloud_relay/handoff_receipt.json` present, the trainer refuses (exit 78; the supervisor stops) to resume any local state that verified cloud bursts (`chain_log.jsonl` `burst_verified`, mirrored `meta.json`) have trained past. `--ignore-cloud-ahead` overrides it and discards the cloud tokens.

## Known issues (ledger)

| Date | Component | Issue | Status |
|---|---|---|---|
| 2026-12-10 | `dashboard/hf_cloud_bridge.py` snapshot pull | Pulled `hf_step_*` snapshots were labelled with the newest cloud eval at pull time instead of the eval at the checkpoint's own step (e.g. `hf_step_0013426`, cloud step 826, carried the step-1000 eval). | Fixed in the repository (`eval_at_or_before`); the live dashboard keeps the old behaviour until its next restart, and snapshots already pulled keep their old labels. |
| 2026-12-10 | `dashboard/hf_cloud_bridge.py` snapshot pull | The remote `latest.json` pointer's `tokens_seen` runs ahead of its `step`: `hf_step_0013426` (weights `state/step_000826`) recorded 233,570,304 tokens = 891 × 262,144 (+17.0 M, +0.7 %); `hf_step_0012742` (cloud step 142) recorded 87,293,952 = 333 × 262,144 (+50 M, +2.2 %). The training log's cloud tokens are always exactly cloud_step × 262,144, so `step` (which also names the weight file) is the reliable field. | Fixed in the repository: cloud tokens are now derived from the checkpoint step. Snapshots already pulled keep their old token counts. |
| 2026-12-10 | `neural_map/extractor.py` | Hard-coded special-token names did not match tokenizer `tok32k_ml_v2` (ids 6-14 wrong names; ids 4, 5 and 15 in the wrong bracket style; ids 20-39 missing). | Fixed: the checkpoint's `tokenizer.json` names take precedence; fallback table corrected. Existing snapshots keep the old labels until re-extracted. |
| 2026-12-10 | Cloud→local hand-back (`train_lm`, coordinator resume) | No path from the cloud relay back to the local coordinator: the cloud's single-GPU `training_state.pt` is not a coordinator state; a weights-only `--resume <HF export>` restarted the LR schedule (and warmup) at token 0; a supervisor restart (`--resume-state latest`) would silently resume the step-12,600 hand-off state and discard the cloud tokens. | Fixed on this branch (`feat/cloud-handback`): `orrery.handback_cloud_to_local` converter + receipt, `--resume-global-tokens` / `--resume-rewarmup-steps`, cloud-ahead guard (exit 78, `--ignore-cloud-ahead`). Not yet merged; the live coordinator imports another worktree. |
