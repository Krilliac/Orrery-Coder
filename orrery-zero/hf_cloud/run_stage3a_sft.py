"""Portable HF Jobs Cloud Runner — Stage 3A Pure-BF16 SFT (250M tokens).

Trains assistant-only loss-masked SFT + 15% anti-forgetting pretraining replay from
`ORRERY_STAGE25_WINNER` using `ORRERY_STAGE3A_FAMILIES`, exporting `ORRERY_BUCKET_WINNER`.
"""
from __future__ import annotations

import json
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
STAGE25_WINNER = Path(os.environ.get("ORRERY_STAGE25_WINNER", str(BUCKET / "stage25-8k-winner")))
FAMILIES_JSON = Path(os.environ.get("ORRERY_STAGE3A_FAMILIES", str(BUCKET / "stage3-mega-v1" / "stage3a_families_bucket.json")))
TOK_DIR = Path(os.environ.get("ORRERY_TOK_DIR", str(BUCKET / "stage3-data-v1" / "tok32k_ml_v2")))
LOCAL_RUN = Path(os.environ.get("ORRERY_LOCAL_RUN", "/tmp/stage3a_sft_run"))
BUCKET_RUN = Path(os.environ.get("ORRERY_BUCKET_RUN", str(BUCKET / "stage3a-sft-run")))
BUCKET_WINNER = Path(os.environ.get("ORRERY_BUCKET_WINNER", str(BUCKET / "stage3a-winner")))
TOTAL_TOKENS = int(os.environ.get("ORRERY_STAGE3A_TOKENS", "250000000"))


def run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def build_stage3a_train_args(
    out_dir: Path,
    *,
    stage25_winner: Path = STAGE25_WINNER,
    families_json: Path = FAMILIES_JSON,
    tok_dir: Path = TOK_DIR,
    total_tokens: int = TOTAL_TOKENS,
) -> list[str]:
    return [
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
        "--intra-doc-mask",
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


def main() -> None:
    for req in (CODE_TAR, STAGE25_WINNER, FAMILIES_JSON, TOK_DIR):
        if not req.exists():
            raise FileNotFoundError(f"Missing required Stage 3A input: {req}")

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

    LOCAL_RUN.mkdir(parents=True, exist_ok=True)
    BUCKET_RUN.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, "-u", "-m", "orrery.train_lm"] + build_stage3a_train_args(
        LOCAL_RUN, total_tokens=TOTAL_TOKENS
    )
    t0 = time.time()
    run(cmd, cwd=CODE_DIR, env=env)
    elapsed_s = round(time.time() - t0, 1)

    latest_meta = json.loads((LOCAL_RUN / "latest.json").read_text(encoding="utf-8"))
    final_pt = LOCAL_RUN / latest_meta["path"]
    local_export = Path("/tmp/stage3a_export")
    if local_export.exists():
        shutil.rmtree(local_export)
    run([
        sys.executable, "-u", "-m", "orrery.export_training_core",
        "--state", str(final_pt),
        "--tokenizer", str(TOK_DIR),
        "--out", str(local_export),
    ], cwd=CODE_DIR, env=env)

    if BUCKET_WINNER.exists():
        shutil.rmtree(BUCKET_WINNER)
    shutil.copytree(local_export, BUCKET_WINNER)
    for mfile in LOCAL_RUN.rglob("metrics.jsonl"):
        shutil.copy2(mfile, BUCKET_RUN / "metrics.jsonl")
    receipt = {
        "stage": "stage3a_sft",
        "total_tokens": TOTAL_TOKENS,
        "final_step": latest_meta.get("step"),
        "elapsed_s": elapsed_s,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (BUCKET_WINNER / "STAGE3A_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("STAGE3A_SFT_COMPLETE:", json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
