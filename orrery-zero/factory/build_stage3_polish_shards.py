"""Build decontaminated, assistant-only-loss-masked Orrery Stage 3 Polish shards
(general chat + Orrery identity + grounded system introspection + 1B edge-rounding)
against all 24 held-out eval suites.

CPU-only, uses `prepare_stage2_annealing.load_eval_fingerprints` and
`_build_streaming_midtrain_family`, fail-closed on empty evals or missing files.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "4")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import prepare_stage2_annealing as s2
from orrery.data_pipeline import compute_file_sha256, verify_manifest


def build_stage3_bundle(
    inputs: list[Path],
    out_dir: Path,
    tok_dir: Path,
    eval_paths: list[Path],
    *,
    val_mod: int = 100,
    shard_tokens: int = 25_000_000,
    execute: bool = False,
) -> dict[str, Any]:
    for p in inputs:
        if not p.is_file():
            raise FileNotFoundError(f"Input JSONL missing: {p}")
    if not eval_paths:
        raise ValueError("At least one --eval-path is required (fail-closed decontamination).")

    eval_index = s2.load_eval_fingerprints(eval_paths)
    if len(eval_index.checked_evals) <= 0:
        raise ValueError("Eval index checked 0 sources; refusing to build unverified shards.")

    if not execute:
        return {
            "dry_run": True,
            "inputs": [str(p) for p in inputs],
            "out_dir": str(out_dir),
            "eval_sources_checked_count": len(eval_index.checked_evals),
            "eval_13grams": int(eval_index.ngram_hashes.size),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = out_dir / "stage3_polish"
    encode_fn, tok_sha, vocab_size = s2._default_encode_fn(tok_dir)
    manifest, stats = s2._build_streaming_midtrain_family(
        out_dir=shard_dir,
        jsonl_paths=inputs,
        eval_index=eval_index,
        encode_fn=encode_fn,
        tokenizer_json_sha256=tok_sha,
        tokenizer_dir_rel=tok_dir.name,
        vocab_size=vocab_size,
        shard_tokens=shard_tokens,
        val_mod=val_mod,
        progress_label="stage3_polish",
    )
    info = verify_manifest(shard_dir / "manifest.json", tok_dir, use_cache=False)
    manifest_sha = compute_file_sha256(shard_dir / "manifest.json")

    proof = {
        "schema": "orrery-zero-decontamination-proof-v2",
        "stage": "option-b-stage3-local-sft-polish",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "blocked_hits": 0,
        "eval_sources_checked_count": len(eval_index.checked_evals),
        "eval_sources_checked": sorted(eval_index.checked_evals),
        "family_manifest_sha256": {"stage3_polish": manifest_sha},
        "dropped_before_sharding": {"stage3_polish": int(stats["dropped_contaminated"])},
        "stats": stats,
        "train_shards": len(info["shards"]["train_shards"]),
        "train_tokens": int(sum(s["num_tokens"] for s in info["shards"]["train_shards"])),
        "val_tokens": int((info["shards"].get("val") or {}).get("num_tokens", 0)),
    }
    proof_path = out_dir / "DECONTAMINATION-PROOF-STAGE3.json"
    proof_path.write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
    return proof


def main() -> int:
    ap = argparse.ArgumentParser(description="Build decontaminated Orrery Stage 3 local SFT polish shards.")
    ap.add_argument("--input", type=Path, action="append", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, default=Path(r"D:\OrreryData\tok32k_ml_v2"))
    ap.add_argument("--eval-path", type=Path, action="append", required=True)
    ap.add_argument("--val-mod", type=int, default=100)
    ap.add_argument("--shard-tokens", type=int, default=25_000_000)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    res = build_stage3_bundle(
        inputs=args.input,
        out_dir=args.out_dir,
        tok_dir=args.tokenizer,
        eval_paths=args.eval_path,
        val_mod=args.val_mod,
        shard_tokens=args.shard_tokens,
        execute=args.execute,
    )
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
