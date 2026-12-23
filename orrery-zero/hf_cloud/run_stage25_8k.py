"""Portable HF Jobs Cloud Runner — Stage 2.5 8K Continued Pretraining (1.50B tokens).

Configures every input/output path via environment variables (defaults match `/bucket/...`
mounted volume layout with zero hardcoded host paths or credentials). Continues pretraining
from `ORRERY_STAGE2_WINNER` at `seq_len=8192`, `rope_theta=150000` (inheriting
`intra_doc_mask=True` from the checkpoint config with `--intra-doc-backend flex`), mirrors
rolling checkpoints to `ORRERY_BUCKET_RUN` preserving `runs/<run_id>/state.step*.pt`, and
atomically publishes the permanent FP32 pre-SFT base (`~3.88 GB` safetensors via
`orrery.export_training_core`) to `ORRERY_BUCKET_WINNER`.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from stage_runner_common import (
    CheckpointSyncThread,
    backup_latest_checkpoint,
    bootstrap_runtime,
    publish_dir_atomic,
    resolve_env_path,
    resolve_optional_env_dir,
    resolve_positive_float_env,
    resolve_positive_int_env,
    restore_latest_checkpoint,
    run_checked,
)

BUCKET = resolve_env_path("ORRERY_BUCKET_ROOT", Path("/bucket"))
CODE_TAR = resolve_env_path("ORRERY_CODE_TAR", BUCKET / "stage3-mega-v1" / "orrery_code_v1.tar.gz")
STAGE2_WINNER = resolve_env_path("ORRERY_STAGE2_WINNER", BUCKET / "stage2-winner")
FAMILIES_JSON = resolve_env_path(
    "ORRERY_STAGE25_FAMILIES", BUCKET / "stage25-8k-v1" / "stage25_8k_families_bucket.json"
)
TOK_DIR = resolve_env_path("ORRERY_TOK_DIR", BUCKET / "stage3-data-v1" / "tok32k_ml_v2")
BUCKET_RUN = resolve_env_path("ORRERY_BUCKET_RUN", BUCKET / "stage25-8k-run", must_be_under=BUCKET)
BUCKET_WINNER = resolve_env_path("ORRERY_BUCKET_WINNER", BUCKET / "stage25-8k-winner", must_be_under=BUCKET)
TOTAL_TOKENS = resolve_positive_int_env("ORRERY_STAGE25_TOKENS", "1500000000")
SYNC_INTERVAL_S = float(resolve_positive_float_env("ORRERY_CKPT_SYNC_SECONDS", "120"))


def build_stage25_train_args(
    out_dir: Path,
    *,
    stage2_winner: Path = STAGE2_WINNER,
    families_json: Path = FAMILIES_JSON,
    tok_dir: Path = TOK_DIR,
    total_tokens: int = TOTAL_TOKENS,
    resume_state: str | None = None,
    steps: int = 0,
) -> list[str]:
    """Build verified `orrery.train_lm` CLI flags for Stage 2.5 8K continued pretraining.

    Note: `--resume` inherits `intra_doc_mask=True` from `stage2_winner/config.json`; passing
    `--intra-doc-mask` alongside `--resume` is rejected by `train_lm._validate_run_args()`.
    Only the runtime backend flag `--intra-doc-backend flex` is passed here.
    """
    args = [
        "--device", "cuda",
        "--resume", str(stage2_winner),
        "--rope-theta", "150000",
        "--data-families", str(families_json),
        "--family-exhaustion", "wrap",
        "--allow-epochs",
        "--tokenizer-dir", str(tok_dir),
        "--out", str(out_dir),
        "--seq-len", "8192",
        "--batch-size", "4",
        "--grad-accum", "8",
        "--total-tokens", str(total_tokens),
        "--schedule", "wsd",
        "--warmup", "100",
        "--decay-frac", "0.25",
        "--fp8-decay-to-bf16-frac", "0.25",
        "--optimizer", "muon",
        "--normuon",
        "--normuon-beta2", "0.95",
        "--muon-lr", "3e-4",
        "--adam-lr", "1.5e-4",
        "--weight-decay", "0.05",
        "--grad-clip", "1.0",
        "--mu-centering",
        "--intra-doc-backend", "flex",
        "--doc-shuffle",
        "--attn-backend", "cudnn",
        "--compile",
        "--compile-mode", "blocks",
        "--compile-ns",
        "--no-batched-ns",
        "--fused-projections",
        "--combine-step-stats",
        "--ocp-fp8-linear",
        "--ocp-fp8-recipe", "mxfp8",
        "--ocp-fp8-cache-weights",
        "--optim-state-dtype", "fp32",
        "--muon-ns-mode", "turbo4_mxfp8",
        "--sr-bf16-weights",
        "--sr-bf16-include-embeddings",
        "--val-split-blob",
        "--eval-every", "500",
        "--val-tokens", "1048576",
        "--eval-batch-size", "2",
        "--log-every", "10",
        "--save-every-minutes", "25",
        "--keep-last", "3",
        "--milestone-every", "2000",
        "--nonfinite-policy", "skip",
        "--nonfinite-max-consecutive", "6",
        "--skip-samples",
        "--skip-init-eval",
    ]
    if resume_state:
        args.extend(["--resume-state", resume_state])
    if steps > 0:
        args.extend(["--steps", str(steps)])
    return args


def main() -> None:
    for req in (CODE_TAR, STAGE2_WINNER, FAMILIES_JSON, TOK_DIR):
        if not req.exists():
            raise FileNotFoundError(f"Missing required Stage 2.5 input: {req}")

    with tempfile.TemporaryDirectory(prefix="orrery_stage25_") as tmp_root_str:
        scratch = Path(tmp_root_str)
        code_dir = resolve_optional_env_dir("ORRERY_CODE_DIR", scratch, "code")
        local_run = resolve_optional_env_dir("ORRERY_LOCAL_RUN", scratch, "run")
        local_export = scratch / "export"

        env = bootstrap_runtime(CODE_TAR, code_dir)
        local_run.mkdir(parents=True, exist_ok=True)
        BUCKET_RUN.mkdir(parents=True, exist_ok=True)

        resume_state = restore_latest_checkpoint(BUCKET_RUN, local_run)
        if resume_state is None and (local_run / "latest.json").is_file():
            resume_state = "latest"

        cmd = [sys.executable, "-u", "-m", "orrery.train_lm"] + build_stage25_train_args(
            local_run, total_tokens=TOTAL_TOKENS, resume_state=resume_state
        )

        syncer = CheckpointSyncThread(
            local_run, BUCKET_RUN, interval_s=SYNC_INTERVAL_S, seed_from_local=(resume_state == "latest")
        )
        syncer.start()
        t0 = time.time()
        try:
            run_checked(cmd, cwd=code_dir, env=env)
        finally:
            syncer.stop()
        elapsed_s = round(time.time() - t0, 1)

        latest_meta, final_pt = backup_latest_checkpoint(local_run, BUCKET_RUN)
        run_checked(
            [
                sys.executable, "-u", "-m", "orrery.export_training_core",
                "--state", str(final_pt),
                "--tokenizer", str(TOK_DIR),
                "--out", str(local_export),
            ],
            cwd=code_dir,
            env=env,
        )

        receipt = {
            "stage": "stage25_8k",
            "total_tokens": TOTAL_TOKENS,
            "rope_theta": 150000,
            "final_step": latest_meta.get("step"),
            "elapsed_s": elapsed_s,
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        (local_export / "STAGE25_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        publish_dir_atomic(local_export, BUCKET_WINNER, bucket_root=BUCKET)
        print("STAGE25_8K_COMPLETE:", json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
