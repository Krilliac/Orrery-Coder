"""Portable HF Jobs Cloud Runner — Stage 3B BF16 DPO + Stage 3D Post-Hoc MTP-D Self-Distillation.

Runs:
  1. Stage 3B DPO via `orrery.posttrain_preferences` (`--allow-agent-markers`, `--lr-schedule cosine`,
     `--max-length 2048`), publishing `best/` + `dpo_metrics.jsonl` atomically to `ORRERY_BUCKET_DPO`.
  2. Stage 3D Post-Hoc MTP-D (`60M` tokens, `--self-distill-alpha 0.5 --self-distill-temp 1.0`)
     on the frozen DPO trunk using a pre-interleaved balanced multi-family uint16 shard,
     publishing atomically to `ORRERY_BUCKET_MTP`.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from stage_runner_common import (
    copy_file_atomic,
    bootstrap_runtime,
    publish_dir_atomic,
    resolve_env_path,
    resolve_optional_env_dir,
    resolve_positive_float_env,
    resolve_positive_int_env,
    run_checked,
    validate_non_root_path,
)

BUCKET = resolve_env_path("ORRERY_BUCKET_ROOT", Path("/bucket"))
CODE_TAR = resolve_env_path("ORRERY_CODE_TAR", BUCKET / "stage3-mega-v1" / "orrery_code_v1.tar.gz")
STAGE3A_MODEL = resolve_env_path("ORRERY_STAGE3A_MODEL", BUCKET / "stage3a-winner")
DPO_TRAIN = resolve_env_path(
    "ORRERY_DPO_TRAIN", BUCKET / "stage3-mega-v1" / "stage3_dpo_v2" / "stage3b_dpo_decon_train.jsonl"
)
DPO_VAL = resolve_env_path(
    "ORRERY_DPO_VAL", BUCKET / "stage3-mega-v1" / "stage3_dpo_v2" / "stage3b_dpo_decon_val.jsonl"
)
MTP_SHARD = resolve_env_path("ORRERY_MTP_SHARD", BUCKET / "stage3-mega-v1" / "mtp_train_mix_v1.bin")
DPO_STEPS = resolve_positive_int_env("ORRERY_DPO_STEPS", "450")
DPO_LR = resolve_positive_float_env("ORRERY_DPO_LR", "5e-7")
DPO_BETA = resolve_positive_float_env("ORRERY_DPO_BETA", "0.1")
MTP_TOKENS = resolve_positive_int_env("ORRERY_MTP_TOKENS", "60000000")
RUN_MTP = os.environ.get("ORRERY_RUN_MTP", "1") == "1"

BUCKET_DPO = resolve_env_path("ORRERY_BUCKET_DPO", BUCKET / "stage3b-dpo-winner", must_be_under=BUCKET)
BUCKET_MTP = resolve_env_path("ORRERY_BUCKET_MTP", BUCKET / "stage3d-mtp-winner", must_be_under=BUCKET)


def build_stage3b_dpo_args(
    *,
    out: Path,
    model: Path = STAGE3A_MODEL,
    train: Path = DPO_TRAIN,
    validation: Path = DPO_VAL,
    steps: int = DPO_STEPS,
    lr: str = DPO_LR,
    beta: str = DPO_BETA,
) -> list[str]:
    return [
        "--model", str(model),
        "--train", str(train),
        "--validation", str(validation),
        "--out", str(out),
        "--steps", str(steps),
        "--batch-size", "4",
        "--grad-accum", "8",
        "--max-length", "2048",
        "--max-records", "25000",
        "--max-pairs-per-prompt", "4",
        "--max-validation-examples", "1000",
        "--head-chunk-size", "256",
        "--lr", str(lr),
        "--lr-schedule", "cosine",
        "--allow-agent-markers",
        "--beta", str(beta),
        "--warmup", "30",
        "--eval-every", "50",
        "--save-every", "100",
        "--log-every", "10",
        "--seed", "42",
        "--device", "cuda",
        "--attn-backend", "cudnn",
    ]


def build_stage3d_mtp_args(
    *,
    trunk_checkpoint: Path,
    out: Path,
    shard: Path = MTP_SHARD,
    tokens: int = MTP_TOKENS,
) -> list[str]:
    return [
        "--trunk-checkpoint", str(trunk_checkpoint),
        "--out", str(out),
        "--shard", str(shard),
        "--tokens", str(tokens),
        "--seq-len", "2048",
        "--batch-size", "8",
        "--grad-accum", "2",
        "--lr", "1e-3",
        "--warmup-frac", "0.05",
        "--seed", "1337",
        "--device", "cuda",
        "--dtype", "bfloat16",
        "--amp", "bf16",
        "--self-distill-alpha", "0.5",
        "--self-distill-temp", "1.0",
    ]


def main() -> None:
    for req in (CODE_TAR, STAGE3A_MODEL, DPO_TRAIN, DPO_VAL):
        if not req.exists():
            raise FileNotFoundError(f"Missing required Stage 3B input: {req}")
    if RUN_MTP and not MTP_SHARD.exists():
        raise FileNotFoundError(f"Missing required Stage 3D MTP shard: {MTP_SHARD}")

    with tempfile.TemporaryDirectory(prefix="orrery_stage3bd_") as tmp_root_str:
        scratch = Path(tmp_root_str)
        code_dir = resolve_optional_env_dir("ORRERY_CODE_DIR", scratch, "code")
        local_dpo = resolve_optional_env_dir("ORRERY_LOCAL_DPO", scratch, "dpo_run")
        local_mtp = resolve_optional_env_dir("ORRERY_LOCAL_MTP", scratch, "mtp_out")

        env = bootstrap_runtime(CODE_TAR, code_dir)

        if local_dpo.exists():
            validate_non_root_path(local_dpo, label="ORRERY_LOCAL_DPO")
            shutil.rmtree(local_dpo)

        t0 = time.time()
        run_checked(
            [sys.executable, "-u", "-m", "orrery.posttrain_preferences"]
            + build_stage3b_dpo_args(out=local_dpo),
            cwd=code_dir,
            env=env,
        )
        dpo_elapsed = round(time.time() - t0, 1)

        dpo_best = local_dpo / "best"
        publish_dir_atomic(dpo_best, BUCKET_DPO, bucket_root=BUCKET)
        # Keep `dpo_best` untouched (preserves `export_integrity.json` file manifest); store metrics alongside.
        metrics_file = local_dpo / "metrics.jsonl"
        if metrics_file.is_file():
            copy_file_atomic(metrics_file, BUCKET_DPO.parent / f"{BUCKET_DPO.name}_metrics.jsonl")
        print(f"STAGE3B_DPO_COMPLETE in {dpo_elapsed}s -> {BUCKET_DPO}", flush=True)

        if RUN_MTP:
            if local_mtp.exists():
                validate_non_root_path(local_mtp, label="ORRERY_LOCAL_MTP")
                shutil.rmtree(local_mtp)
            t1 = time.time()
            run_checked(
                [sys.executable, "-u", str(code_dir / "orrery-zero" / "ladder" / "train_mtp_head_posthoc.py")]
                + build_stage3d_mtp_args(trunk_checkpoint=dpo_best, out=local_mtp),
                cwd=code_dir,
                env=env,
            )
            mtp_elapsed = round(time.time() - t1, 1)
            publish_dir_atomic(local_mtp, BUCKET_MTP, bucket_root=BUCKET)
            print(f"STAGE3D_MTP_COMPLETE in {mtp_elapsed}s -> {BUCKET_MTP}", flush=True)


if __name__ == "__main__":
    main()
