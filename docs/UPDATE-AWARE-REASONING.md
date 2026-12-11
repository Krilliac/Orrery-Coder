# Orrery Update-Aware Reasoning & Layer B Active Self-Repair

**Branch:** `ag/orrery-stage2-prep`  
**Status:** Layers 1, 2, 3A, 3B, and Layer B (`ResidualHealthGate`) implemented and CPU-verified (`0 MB` GPU VRAM, zero disruption to live Stage 1).

Update-Aware Reasoning addresses the three core failure modes where compact (`~1B`) coding/agent models break down in real multi-step engineering workflows:

1. **Stale-state reasoning after edits/revisions** (reasoning from pre-edit line numbers, old function signatures, or superseded requirements).
2. **Version/environment drift hallucinations** (guessing mutable CLI flags, library APIs, or live host telemetry from frozen pretraining weights).
3. **Static forward state & noisy self-updates** (additive memory smearing old+new facts together, or consolidating unverified/zero-test fixes into weights).

---

## Layer 1 & Layer 2 — Immediate Stage 3 Polish SFT (Zero Stage 1 Restart)

Implemented in `orrery-zero/factory/generate_stage3_polish_sft.py` and materialized into `stage3_polish_bundle_v2` (24-suite decontaminated, `blocked_hits == 0`, Orrery ChatML v1 with `<think>`=20/`</think>`=21, assistant-only loss-masked):

- **`delta_state_propagation` (`1,000` unique rows):** Explicit `PRIOR STATE -> UPDATE -> INVALIDATED callers/tests/line offsets -> PROPAGATE` traces across multi-file signature changes, exception-contract changes, and within-file line shifts.
- **`midchat_requirement_update` (`800` unique rows):** Multi-turn requirement revisions where Orrery explicitly preserves unchanged constraints while rewriting only invalidated components (e.g., JSON slurp -> streaming NDJSON, single-threaded -> `ThreadingHTTPServer`, legacy manifest fallback + bool rejection).
- **`version_drift_verification` (`800` unique rows):** Distinguishes mutable versioned CLI/package surfaces from stable invariants; invokes live read-only checks when tools exist, or states an honest caveat + exact local verification command when ungrounded.
- **`post_update_invalidation` (`600` unique rows):** Enforces that any edit or manifest change invalidates earlier green test counts, compiled binaries, and SHA-256 proofs until re-verified after the latest change.

---

## Layer 3A — Sleep-Wake Verified Failure-to-Update Consolidation

Implemented in `orrery/update_aware_consolidation.py`:

- **Fail-closed verification gate (`validate_episode`):** Rejects any failure→repair episode unless `exit_code == 0`, `tests_executed >= 1`, `tests_failed == 0`, `repaired_attempt != failed_attempt`, zero personal paths/credentials match, and optional 24-suite `EvalFingerprintIndex` check passes. It is also task-pinned against test-based reward hacking: the receipt command must equal the task's `task_test_command`, the pinned `task_test_files` hashes must be unchanged in `test_files_after`, diff repairs may only touch `task_editable_paths` (never test or runner-config files), Python repairs must parse, and episodes without a task test spec are rejected (`missing_task_test_spec`). Details: [TRAINING.md](TRAINING.md) Stage 3C.
- **Native update-aware trace formatting (`episode_to_training_row`):** Emits Orrery ChatML v1 `"segments"` rows (`supervised=False` on prompts, broken attempts, and `<tool_response>`; `supervised=True` on `<think>` delta diagnosis, verification call, and verified repair).
- **Provenance ledger (`consolidate_episodes`):** Deduplicates by `content_sha256` and appends every accepted/rejected/duplicate decision + verification receipt + `parent_checkpoint` pointer to `update_ledger.jsonl` for auditable rollback.

---

## Layer 3B — Step-0-Lossless Surprise-Gated Associative Delta Cell

Implemented in `orrery/update_aware_state.py` (`UpdateAwareDeltaCell`, `delta_rule_update_step`), designed to drop into next-gen Orrery trunks (or step-0-lossless warm-start onto trained checkpoints via `ZeroInitLinear`, matching `orrery/delta_core.py`):

```text
v_hat_t = S_{t-1} @ k_hat_t                  # current belief for key k_t
e_t     = v_t - v_hat_t                      # update surprise residual
S_t     = alpha_t * S_{t-1} + beta_t * e_t k_hat_t^T
y_t     = x_t + ZeroInitLinear(S_t @ q_hat_t)
```

**Verified properties (`orrery/tests/test_update_aware_reasoning.py`):**
- **Exact overwrite without forgetting:** Writing `(k_A -> v_1)`, `(k_B -> v_2)`, then updating `(k_A -> v_3)` retrieves exact `v_3` for `k_A` and exact `v_2` for orthogonal `k_B`, while `surprise_norm` spikes on updates and drops to `< 1e-6` on unchanged re-observations.
- **Step-0 lossless (`0.0` exact logit diff):** `torch.equal(cell(x), x)` at initialization.
- **Exact streaming decode parity (`< 1e-5`):** `forward_step(x_t, state)` matches full-sequence `forward(x)` across outputs, states, and surprise telemetry.
- **Strict causality & finite autograd:** Future token perturbations yield exact `0.0` effect on earlier outputs; all parameter gradients are finite.

---

## Layer B — Forward-Pass Residual Health & Contradiction Gate (Active Self-Repair)

Implemented in `orrery/residual_health_gate.py` (`ResidualHealthGate`, `ResidualHealthGraft`, `generate_with_health_repair`), designed to graft non-invasively onto any pretrained `OrreryForCausalLM` trunk at sentinel layers (default L10 / L15 / L19 on 20-layer Orrery 1B) with **exact `0.0` step-0 warm-start logit diff** (`ZeroInitLinear`):

- **Fault Signal 1 — Outlier & Quantization Blow-Up:** Per-token RMS norm ratio vs. strictly causal healthy baseline EMA + per-channel excess kurtosis (catches single-channel FP8/INT4 spikes even when total RMS barely doubles) + NaN/Inf fail-safe recovery. Dampens only the anomalous layer delta `(h_out - h_in)` while leaving healthy tokens bit-for-bit untouched (`0.0` diff).
- **Fault Signal 2 — Repetition-Loop & Entropy Collapse:** Strictly causal sliding cosine-similarity window (`lags 1..W`) orthogonalizes repeating attractor deltas in hidden space; `generate_with_health_repair` pairs internal gate signals with periodic token-loop (`period 1..16`) and Shannon-entropy-collapse detection to trigger bounded **latent backtracking** (clean prefix rollback + targeted looping-subspace logit penalty + elevated recovery temperature).
- **Fault Signal 3 — Contradiction & Refinement Trigger:** Consumes `surprise_norm` from `UpdateAwareDeltaCell` and sets `needs_refinement`, optionally executing bounded extra FFN refinement passes on triggered tokens only (KV-cache safe).
- **Verified properties (`orrery/tests/test_residual_health_gate.py`):** Exact `0.0` step-0 warm-start logit diff on real `OrreryForCausalLM` (FP32 & BF16), strict causality, `< 1e-5` streaming `forward_step` parity, finite autograd, single-channel kurtosis + RMS + NaN outlier clamping, hidden-state loop orthogonalization, `UpdateAwareDeltaCell` contradiction -> refinement pass execution, and periodic token-loop breaking (`helloworlds-` style) via latent backtracking.
