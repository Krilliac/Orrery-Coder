"""Portable HF Jobs Cloud Runner — Stage 2.5 8K Continued Pretraining (1.50B tokens).

Configures every input/output path via environment variables (defaults match `/bucket/...`
mounted volume layout with zero hardcoded host paths or credentials). Runs a fast 12-step
`--ocp-fp8-skip-narrow-kv` throughput A/B probe before training `seq_len=8192`,
`rope_theta=150000`, and exports the permanent BF16 pre-SFT base via `export_training_core`.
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
STAGE2_WINNER = Path(os.environ.get("ORRERY_STAGE2_WINNER", str(BUCKET / "stage2-winner")))
FAMILIES_JSON = Path(os.environ.get("ORRERY_STAGE25_FAMILIES", str(BUCKET / "stage25-8k-v1" / "stage25_8k_families_bucket.json")))
TOK_DIR = Path(os.environ.get("ORRERY_TOK_DIR", str(BUCKET / "stage3-data-v1" / "tok32k_ml_v2")))
LOCAL_RUN = Path(os.environ.get("ORRERY_LOCAL_RUN", "/tmp/stage25_8k_run"))
BUCKET_RUN = Path(os.environ.get("ORRERY_BUCKET_RUN", str(BUCKET / "stage25-8k-run")))
BUCKET_WINNER = Path(os.environ.get("ORRERY_BUCKET_WINNER", str(BUCKET / "stage25-8k-winner")))
TOTAL_TOKENS = int(os.environ.get("ORRERY_STAGE25_TOKENS", "1500000000"))
SKIP_AB_PROBE = os.environ.get("ORRERY_SKIP_AB_PROBE", "0") == "1"


def run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd, env=env, check=check)


def bootstrap_code_and_deps() -> dict[str, str]:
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
    return env


def build_stage25_train_args(
    out_dir: Path,
    *,
    stage2_winner: Path = STAGE2_WINNER,
    families_json: Path = FAMILIES_JSON,
    tok_dir: Path = TOK_DIR,
    total_tokens: int = TOTAL_TOKENS,
    skip_narrow_kv: bool = False,
    steps: int = 0,
) -> list[str]:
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
    if skip_narrow_kv:
        args.append("--ocp-fp8-skip-narrow-kv")
    if steps > 0:
        args.extend(["--steps", str(steps)])
    return args


def probe_skip_narrow_kv(env: dict[str, str]) -> bool:
    if SKIP_AB_PROBE:
        return False
    results: dict[str, float] = {}
    for label, flag in (("default_mxfp8", False), ("skip_narrow_kv", True)):
        pdir = Path(f"/tmp/ab_probe_{label}")
        if pdir.exists():
            shutil.rmtree(pdir)
        t0 = time.time()
        cmd = [sys.executable, "-u", "-m", "orrery.train_lm"] + build_stage25_train_args(
            pdir, total_tokens=10_000_000, skip_narrow_kv=flag, steps=12
        )
        cp = run(cmd, cwd=CODE_DIR, env=env, check=False)
        elapsed = time.time() - t0
        shutil.rmtree(pdir, ignore_errors=True)
        if cp.returncode == 0:
            results[label] = elapsed
            print(f"[AB_PROBE] {label}: OK in {elapsed:.1f}s", flush=True)
        else:
            print(f"[AB_PROBE] {label}: FAILED rc={cp.returncode}", flush=True)
    if "skip_narrow_kv" in results and "default_mxfp8" in results:
        winner = results["skip_narrow_kv"] < results["default_mxfp8"] * 0.98
        print(f"[AB_PROBE] winner skip_narrow_kv={winner} ({results})", flush=True)
        return winner
    return False


def main() -> None:
    for req in (CODE_TAR, STAGE2_WINNER, FAMILIES_JSON, TOK_DIR):
        if not req.exists():
            raise FileNotFoundError(f"Missing required Stage 2.5 input: {req}")

    env = bootstrap_code_and_deps()
    skip_kv = probe_skip_narrow_kv(env)

    LOCAL_RUN.mkdir(parents=True, exist_ok=True)
    BUCKET_RUN.mkdir(parents=True, exist_ok=True)
    resume_state = None
    if (BUCKET_RUN / "latest.json").is_file():
        meta = json.loads((BUCKET_RUN / "latest.json").read_text(encoding="utf-8"))
        b_pt = BUCKET_RUN / meta["path"]
        if b_pt.is_file():
            dst = LOCAL_RUN / meta["path"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(b_pt, dst)
            shutil.copy2(BUCKET_RUN / "latest.json", LOCAL_RUN / "latest.json")
            resume_state = "latest"
            print(f"[RESUME] Restored bucket checkpoint step={meta.get('step')}", flush=True)

    cmd = [sys.executable, "-u", "-m", "orrery.train_lm"] + build_stage25_train_args(
        LOCAL_RUN, total_tokens=TOTAL_TOKENS, skip_narrow_kv=skip_kv
    )
    if resume_state:
        cmd.extend(["--resume-state", resume_state])

    t0 = time.time()
    run(cmd, cwd=CODE_DIR, env=env, check=True)
    elapsed_s = round(time.time() - t0, 1)

    latest_meta = json.loads((LOCAL_RUN / "latest.json").read_text(encoding="utf-8"))
    final_pt = LOCAL_RUN / latest_meta["path"]
    local_export = Path("/tmp/stage25_8k_export")
    if local_export.exists():
        shutil.rmtree(local_export)
    run([
        sys.executable, "-u", "-m", "orrery.export_training_core",
        "--state", str(final_pt),
        "--tokenizer", str(TOK_DIR),
        "--out", str(local_export),
    ], cwd=CODE_DIR, env=env, check=True)

    if BUCKET_WINNER.exists():
        shutil.rmtree(BUCKET_WINNER)
    shutil.copytree(local_export, BUCKET_WINNER)
    shutil.copy2(final_pt, BUCKET_RUN / final_pt.name)
    shutil.copy2(LOCAL_RUN / "latest.json", BUCKET_RUN / "latest.json")
    for mfile in LOCAL_RUN.rglob("metrics.jsonl"):
        shutil.copy2(mfile, BUCKET_RUN / "metrics.jsonl")
    receipt = {
        "stage": "stage25_8k",
        "total_tokens": TOTAL_TOKENS,
        "rope_theta": 150000,
        "skip_narrow_kv": skip_kv,
        "final_step": latest_meta.get("step"),
        "elapsed_s": elapsed_s,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (BUCKET_WINNER / "STAGE25_RECEIPT.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("STAGE25_8K_COMPLETE:", json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
