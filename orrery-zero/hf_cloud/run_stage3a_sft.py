"""Portable HF Jobs Cloud Runner — Stage 3A Pure-BF16 SFT (250M tokens).

Trains assistant-only loss-masked SFT + 15% anti-forgetting pretraining replay from
`ORRERY_STAGE25_WINNER` using `ORRERY_STAGE3A_FAMILIES`, mirroring rolling checkpoints to
`ORRERY_BUCKET_RUN` (preserving `runs/<run_id>/state.step*.pt`) and atomically publishing the
exported model (`orrery.export_training_core`, FP32 safetensors) to `ORRERY_BUCKET_WINNER`.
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
STAGE25_WINNER = resolve_env_path("ORRERY_STAGE25_WINNER", BUCKET / "stage25-8k-winner")
FAMILIES_JSON = resolve_env_path(
    "ORRERY_STAGE3A_FAMILIES", BUCKET / "stage3-mega-v1" / "stage3a_families_bucket.json"
)
TOK_DIR = resolve_env_path("ORRERY_TOK_DIR", BUCKET / "stage3-data-v1" / "tok32k_ml_v2")
BUCKET_RUN = resolve_env_path("ORRERY_BUCKET_RUN", BUCKET / "stage3a-sft-run", must_be_under=BUCKET)
BUCKET_WINNER = resolve_env_path("ORRERY_BUCKET_WINNER", BUCKET / "stage3a-winner", must_be_under=BUCKET)
TOTAL_TOKENS = resolve_positive_int_env("ORRERY_STAGE3A_TOKENS", "250000000")
SYNC_INTERVAL_S = float(resolve_positive_float_env("ORRERY_CKPT_SYNC_SECONDS", "120"))


def build_stage3a_train_args(
    out_dir: Path,
    *,
    stage25_winner: Path = STAGE25_WINNER,
    families_json: Path = FAMILIES_JSON,
    tok_dir: Path = TOK_DIR,
    total_tokens: int = TOTAL_TOKENS,
    resume_state: str | None = None,
) -> list[str]:
    """Build verified `orrery.train_lm` CLI flags for Stage 3A pure-BF16 SFT.

    Note: `--resume` inherits `intra_doc_mask=True` from `stage25_winner/config.json`; only
    `--intra-doc-backend flex` is passed here.
    """
    args = [
        "--device", "cuda",
        "--resume", str(stage25_winner),
        "--data-families", str(families_json),
        "--family-exhaustion", "wrap",
        "--allow-epochs",
        "--tokenizer-dir", str(tok_dir),
        "--out", str(out_dir),
        "--seq-len", "4096",
        "--batch-size", "8",
        "--grad-accum", "4",
        "--total-tokens", str(total_tokens),
        "--schedule", "wsd",
        "--warmup", "60",
        "--decay-frac", "0.80",
        "--optimizer", "muon",
        "--normuon",
        "--normuon-beta2", "0.95",
        "--muon-lr", "1.5e-4",
        "--adam-lr", "6e-5",
        "--weight-decay", "0.02",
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
        "--optim-state-dtype", "fp32",
        "--muon-ns-mode", "turbo4",
        "--sr-bf16-weights",
        "--sr-bf16-include-embeddings",
        "--eval-every", "250",
        "--val-tokens", "524288",
        "--eval-batch-size", "4",
        "--log-every", "20",
        "--save-every-minutes", "20",
        "--keep-last", "2",
        "--nonfinite-policy", "skip",
        "--nonfinite-max-consecutive", "4",
        "--skip-samples",
        "--skip-init-eval",
    ]
    if resume_state:
        args.extend(["--resume-state", resume_state])
    return args


def main() -> None:
    for req in (CODE_TAR, STAGE25_WINNER, FAMILIES_JSON, TOK_DIR):
        if not req.exists():
            raise FileNotFoundError(f"Missing required Stage 3A input: {req}")

    with tempfile.TemporaryDirectory(prefix="orrery_stage3a_") as tmp_root_str:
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

        cmd = [sys.executable, "-u", "-m", "orrery.train_lm"] + build_stage3a_train_args(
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
            "stage": "stage3a_sft",
            "total_tokens": TOTAL_TOKENS,
            "final_step": latest_meta.get("step"),
            "elapsed_s": elapsed_s,
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        (local_export / "STAGE3A_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        publish_dir_atomic(local_export, BUCKET_WINNER, bucket_root=BUCKET)
        print("STAGE3A_SFT_COMPLETE:", json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
