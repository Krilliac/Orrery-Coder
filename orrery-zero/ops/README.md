# Orrery Ops — Live Web Viewers, Milestone Exporter & HF Cloud Relay

Portable, CPU-only (`CUDA_VISIBLE_DEVICES=-1`, `0 MB` local GPU VRAM) operational tools for monitoring and exporting Orrery 1B training runs across both local 2-GPU DiLoCo and Hugging Face Jobs cloud GPU bursts:

- **`dashboard/` (`:8788` Orrery Command Center):** Localhost-only (`127.0.0.1`) control & telemetry dashboard with CSRF-protected POST controls, secret-scrubbed log tails, CPU-only Model Playground, and **`hf_cloud_bridge.py`** for live HF Jobs GPU monitoring (`HfApi.inspect_job` + `fetch_job_logs` + remote `latest.json`, budget tracker, gold HF continuation curve, and 1-click snapshot pull to the 3D Neural Map).
- **`neural_map/` (`:8789` 3D Live Neural Map):** Real-weight Three.js telemetry viewer (112,640 SwiGLU neurons, 320Q/80KV GQA heads, value-residual skip core, inter-layer circuits, 3D PCA token embeddings) with CPU mmap `extractor.py` supporting local `.pt` / HF `.safetensors` exports AND pulled HF Cloud checkpoints (`*.B · HF`). Pass `--run-dir <path>` so snapshots live under `<run_dir>/neural_map/snapshots/` (never inside the git repo). Vendor Three.js r160+ (`three.module.min.js` and `OrbitControls.js`) into `<run_dir>/neural_map/vendor/` (or `neural_map/vendor/`) before opening the 3D scene offline.
- **`checkpoint_pipeline.py`:** CPU-only `.pt` → HF safetensors + GGUF export, faithful CPU `OrreryForCausalLM` + optional value-residual `sonder-infer` smoke verification, and fail-closed `private=True` HF stage upload (`HF_HUB_DISABLE_XET=1`).
- **`stage1_cloud_relay.py`:** Dry-run-by-default HF Jobs Stage 1 relay burst launcher and fail-closed sequential burst supervisor (strict cumulative USD spend cap, `--staging-family` single-family pretrain reuse, automatic `active_relay.json` updates for `:8788` and `:8789`).

All host-specific paths are configured via CLI flags or environment variables (`ORRERY_RUN_DIR`, `ORRERY_TOK_DIR`, `ORRERY_REPO_ROOT`, `ORRERY_HF_REPO`, `ORRERY_HF_NAMESPACE`, `ORRERY_NODE1_SSH_HOST`, `ORRERY_NODE1_WORK_DIR`, `ORRERY_SONDER_INFER_BIN`).

## Known issues (ledger)

| Date | Component | Issue | Status |
|---|---|---|---|
| 2026-12-10 | `dashboard/hf_cloud_bridge.py` snapshot pull | Pulled `hf_step_*` snapshots were labelled with the newest cloud eval at pull time instead of the eval at the checkpoint's own step (e.g. `hf_step_0013426`, cloud step 826, carried the step-1000 eval). | Fixed in the repository (`eval_at_or_before`); the live dashboard keeps the old behaviour until its next restart, and snapshots already pulled keep their old labels. |
| 2026-12-10 | `dashboard/hf_cloud_bridge.py` snapshot pull | The remote `latest.json` pointer's `tokens_seen` runs ahead of its `step`: `hf_step_0013426` (weights `state/step_000826`) recorded 233,570,304 tokens = 891 × 262,144 (+17.0 M, +0.7 %); `hf_step_0012742` (cloud step 142) recorded 87,293,952 = 333 × 262,144 (+50 M, +2.2 %). The training log's cloud tokens are always exactly cloud_step × 262,144, so `step` (which also names the weight file) is the reliable field. | Fixed in the repository: cloud tokens are now derived from the checkpoint step. Snapshots already pulled keep their old token counts. |
| 2026-12-10 | `neural_map/extractor.py` | Hard-coded special-token names did not match tokenizer `tok32k_ml_v2` (ids 6-14 wrong names; ids 4, 5 and 15 in the wrong bracket style; ids 20-39 missing). | Fixed: the checkpoint's `tokenizer.json` names take precedence; fallback table corrected. Existing snapshots keep the old labels until re-extracted. |
