"""Portable HF Jobs Cloud Runner — Stage 3B BF16 DPO + Stage 3D Post-Hoc MTP-D Self-Distillation.

Runs:
  1. Stage 3B DPO via `orrery.posttrain_preferences` (`--allow-agent-markers`, `--lr-schedule cosine`,
     `--max-length 2048`).
  2. Stage 3D Post-Hoc MTP-D (`60M` tokens, `--self-distill-alpha 0.5 --self-distill-temp 1.0`)
     on the frozen DPO trunk using a pre-interleaved balanced multi-family uint16 shard.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

BUCKET = Path(os.environ.get("ORRERY_BUCKET_ROOT", "/bucket"))
CODE_TAR = Path(os.environ.get("ORRERY_CODE_TAR", str(BUCKET / "stage3-mega-v1" / "orrery_code_v1.tar.gz")))
CODE_DIR = Path(os.environ.get("ORRERY_CODE_DIR", "/tmp/orrery_code"))
STAGE3A_MODEL = Path(os.environ.get("ORRERY_STAGE3A_MODEL", str(BUCKET / "stage3a-winner")))
DPO_TRAIN = Path(os.environ.get("ORRERY_DPO_TRAIN", str(BUCKET / "stage3-mega-v1" / "stage3_dpo_v2" / "stage3b_dpo_decon_train.jsonl")))
DPO_VAL = Path(os.environ.get("ORRERY_DPO_VAL", str(BUCKET / "stage3-mega-v1" / "stage3_dpo_v2" / "stage3b_dpo_decon_val.jsonl")))
MTP_SHARD = Path(os.environ.get("ORRERY_MTP_SHARD", str(BUCKET / "stage3-mega-v1" / "mtp_train_mix_v1.bin")))
DPO_STEPS = int(os.environ.get("ORRERY_DPO_STEPS", "450"))
DPO_LR = os.environ.get("ORRERY_DPO_LR", "5e-7")
DPO_BETA = os.environ.get("ORRERY_DPO_BETA", "0.1")
MTP_TOKENS = int(os.environ.get("ORRERY_MTP_TOKENS", "60000000"))
RUN_MTP = os.environ.get("ORRERY_RUN_MTP", "1") == "1"

LOCAL_DPO = Path(os.environ.get("ORRERY_LOCAL_DPO", "/tmp/stage3b_dpo_run"))
LOCAL_MTP = Path(os.environ.get("ORRERY_LOCAL_MTP", "/tmp/stage3d_mtp_out"))
BUCKET_DPO = Path(os.environ.get("ORRERY_BUCKET_DPO", str(BUCKET / "stage3b-dpo-winner")))
BUCKET_MTP = Path(os.environ.get("ORRERY_BUCKET_MTP", str(BUCKET / "stage3d-mtp-winner")))


def run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def build_stage3b_dpo_args(
    *,
    model: Path = STAGE3A_MODEL,
    train: Path = DPO_TRAIN,
    validation: Path = DPO_VAL,
    out: Path = LOCAL_DPO,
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
    out: Path = LOCAL_MTP,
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

    if CODE_DIR.exists():
        shutil.rmtree(CODE_DIR)
    CODE_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(CODE_TAR, "r:gz") as tf:
        tf.extractall(CODE_DIR, filter="data")

    run([
        sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir",
        "transformers==5.25.0", "kernels>=0.19.1,<0.20", "safetensors>=0.4.5", "tokenizers>=0.21.0",
    ])
    env = os.environ.copy()
    env["PYTHONPATH"] = str(CODE_DIR)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    if LOCAL_DPO.exists():
        shutil.rmtree(LOCAL_DPO)

    t0 = time.time()
    run(
        [sys.executable, "-u", "-m", "orrery.posttrain_preferences"] + build_stage3b_dpo_args(),
        cwd=CODE_DIR,
        env=env,
    )
    dpo_elapsed = round(time.time() - t0, 1)

    if BUCKET_DPO.exists():
        shutil.rmtree(BUCKET_DPO)
    shutil.copytree(LOCAL_DPO / "best", BUCKET_DPO)
    shutil.copy2(LOCAL_DPO / "metrics.jsonl", BUCKET_DPO / "dpo_metrics.jsonl")
    print(f"STAGE3B_DPO_COMPLETE in {dpo_elapsed}s -> {BUCKET_DPO}", flush=True)

    if RUN_MTP:
        if LOCAL_MTP.exists():
            shutil.rmtree(LOCAL_MTP)
        t1 = time.time()
        run(
            [sys.executable, "-u", str(CODE_DIR / "orrery-zero" / "ladder" / "train_mtp_head_posthoc.py")]
            + build_stage3d_mtp_args(trunk_checkpoint=LOCAL_DPO / "best"),
            cwd=CODE_DIR,
            env=env,
        )
        mtp_elapsed = round(time.time() - t1, 1)
        if BUCKET_MTP.exists():
            shutil.rmtree(BUCKET_MTP)
        shutil.copytree(LOCAL_MTP, BUCKET_MTP)
        print(f"STAGE3D_MTP_COMPLETE in {mtp_elapsed}s -> {BUCKET_MTP}", flush=True)


if __name__ == "__main__":
    main()
