"""Orrery-Zero Phase-1/2 core smoke verification driving the real ``orrery/train_lm.py`` trainer (T8).

Replaces raw AdamW/custom training loop with real ``train_lm.main`` execution using
``HybridMuonAdamW``, WSD schedule, ``PinnedShardLoader`` format-2 `.bin` shards,
verified tokenizer/manifest SHA-256 checks, atomic ``training_state.pt``, release
card/hygiene validation, and reload logit parity check.

Usage:
  # CPU smoke verification (Wave 1, CUDA disabled):
  $env:CUDA_VISIBLE_DEVICES="-1"
  python orrery-zero/train/smoke_orrery_zero_phase1.py --device cpu --tiny-smoke --steps 6 --receipt-out <path>

  # Wave 2 RTX 5070 Ti GPU verification:
  python orrery-zero/train/smoke_orrery_zero_phase1.py --device cuda --preset zero-core-smoke-60m --steps 60
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import torch
from transformers import AutoModelForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orrery import train_lm  # noqa: E402
from orrery.artifact_paths import resolve_work_root  # noqa: E402
from orrery.data_pipeline import prepare_shards, verify_manifest  # noqa: E402
from orrery.hf_pro_stream import publish_factory_dataset_to_hf  # noqa: E402
from orrery.push_to_hf import card_feature_tags, check_model_card  # noqa: E402
from orrery.release_hygiene import audit_release_json  # noqa: E402

DEFAULT_WORK = resolve_work_root(REPO_ROOT)
DEFAULT_DATA_DIR = DEFAULT_WORK / "orrery-zero" / "pretrain_shards"
DEFAULT_FACTORY_DATA_DIR = DEFAULT_WORK / "orrery-zero" / "data"
DEFAULT_TOKENIZER_DIR = DEFAULT_WORK / "orrery-zero" / "tokenizer" / "tok32k_code_v2"
DEFAULT_OUT_DIR = DEFAULT_WORK / "orrery-zero" / "checkpoints" / "smoke-core"
DEFAULT_RECEIPT_PATH = Path(__file__).resolve().with_name("SMOKE-PHASE1-RECEIPT.json")


def _build_synthetic_shards(work: Path, *, vocab_size: int = 512, seq_len: int = 32) -> tuple[Path, Path]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    tok_dir = work / "tokenizer"
    data_dir = work / "shards"
    docs = [
        {"text": f"def helper_{i}(n_{i}):\n    total = n_{i} * {(i % 5) + 1}\n    return total + {i}\n"}
        for i in range(120)
    ]
    pq_path = work / "synth.parquet"
    pq.write_table(pa.table({"text": [d["text"] for d in docs]}), pq_path)
    train_lm.build_or_load_tokenizer(
        tok_dir,
        dataset_name="synthetic/t8-smoke",
        dataset_config="v1",
        vocab_size=vocab_size,
        sample_bytes=65536,
        seed=1337,
        data_files=str(pq_path),
    )
    prepare_shards(
        out_dir=data_dir,
        tokenizer_dir=tok_dir,
        dataset="synthetic/t8-smoke",
        config="v1",
        skip_tokenizer_docs=0,
        val_docs=10,
        train_tokens=max(seq_len * 32, 1024),
        shard_tokens=max(seq_len * 16, 512),
        dataset_iter=docs,
    )
    return tok_dir, data_dir


def load_release_model(release_dir: Path | str, *, trust_remote_code: bool = False) -> Any:
    """Reload a release for the parity check; checkpoint-bundled remote code runs only on explicit opt-in."""
    if trust_remote_code:
        return AutoModelForCausalLM.from_pretrained(str(release_dir), trust_remote_code=True)
    from orrery.modeling_orrery import OrreryForCausalLM

    return OrreryForCausalLM.from_pretrained(str(release_dir), trust_remote_code=False)


def run_smoke(
    *,
    device_spec: str = "auto",
    preset: str = "zero-core-smoke-60m",
    steps: int = 60,
    seq_len: int = 512,
    batch_size: int = 2,
    grad_accum: int = 2,
    deltanet_backend: str = "auto",
    tokenizer_dir: Path | None = None,
    data_dir: Path | None = None,
    out_dir: Path | None = None,
    receipt_out: Path | None = None,
    tiny_smoke: bool = False,
    seed: int = 1337,
    trust_remote_code: bool = False,
) -> dict[str, Any]:
    """Run smoke training strictly through ``orrery.train_lm.main`` (HybridMuonAdamW)."""
    device = train_lm.resolve_training_device(device_spec)
    eff_out = Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR
    if eff_out.exists():
        shutil.rmtree(eff_out)
    eff_out.mkdir(parents=True, exist_ok=True)
    eff_receipt = Path(receipt_out) if receipt_out is not None else DEFAULT_RECEIPT_PATH

    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    orig_tiny = dict(train_lm.PRESETS.get("tiny", {}))
    eff_preset = preset
    allow_legacy = False
    try:
        if tiny_smoke:
            temp_ctx = tempfile.TemporaryDirectory(prefix="orrery_t8_tiny_")
            tmp = Path(temp_ctx.name)
            eff_tok, eff_data = _build_synthetic_shards(tmp, vocab_size=512, seq_len=seq_len)
            eff_preset = "tiny"
            allow_legacy = True
            train_lm.PRESETS["tiny"] = dict(
                hidden_size=48,
                intermediate_size=96,
                num_prelude_layers=0,
                num_trunk_layers=2,
                num_coda_layers=0,
                num_recursions=1,
                max_recursions=1,
                num_attention_heads=3,
                num_key_value_heads=1,
                deltanet_heads=3,
                deltanet_head_dim=16,
                deltanet_chunk_size=8,
                deltanet_decay_mode="mamba2",
                prelude_layer_types=[],
                trunk_layer_types=["gqa", "gqa"],
                coda_layer_types=[],
                loop_lora_rank=0,
                use_loop_cond=False,
                use_prelude_injection=False,
                use_mor_gating=False,
                use_engram=False,
                num_experts=1,
                logit_softcap=0.0,
                use_chunked_ce=True,
                use_value_residual=False,
                max_position_embeddings=max(64, seq_len),
            )
        else:
            eff_tok = Path(tokenizer_dir) if tokenizer_dir is not None else DEFAULT_TOKENIZER_DIR
            eff_data = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR

        verify_manifest(eff_data, tokenizer_dir=eff_tok)

        argv = [
            "--preset", eff_preset,
            "--device", device_spec,
            "--data-dir", str(eff_data),
            "--tokenizer-dir", str(eff_tok),
            "--out", str(eff_out),
            "--optimizer", "muon",
            "--schedule", "wsd",
            "--steps", str(int(steps)),
            "--seq-len", str(int(seq_len)),
            "--batch-size", str(int(batch_size)),
            "--grad-accum", str(int(grad_accum)),
            "--warmup", str(max(1, min(int(steps) // 4, 20))),
            "--eval-every", str(max(1, int(steps) // 3)),
            "--log-every", "1",
            "--save-state-every", str(max(1, int(steps) // 2)),
            "--deltanet-backend", deltanet_backend,
            "--allow-epochs",
            "--skip-samples",
            "--seed", str(int(seed)),
        ]
        if allow_legacy:
            argv.append("--allow-legacy-tokenizer")

        metrics = train_lm.main(argv)
        if metrics['optimizer'] != 'muon':
            raise RuntimeError("Smoke run did not use the requested Muon optimizer")
        if int(metrics['steps_completed']) != int(steps):
            raise RuntimeError("Training stopped before the requested step count")

        release_dir = Path(metrics["release_dir"])
        state_file = Path(metrics["state_path"])
        if not state_file.is_file():
            raise RuntimeError(f"Missing saved training_state.pt at {state_file}")
        if not (release_dir / 'config.json').is_file():
            raise RuntimeError("Release is missing config.json")

        # Verify CPU reload parity
        orig_model = load_release_model(release_dir, trust_remote_code=trust_remote_code).float().eval()
        reloaded = load_release_model(release_dir, trust_remote_code=trust_remote_code).float().eval()
        probe_ids = torch.tensor([[1, 5, 9, 13, 17, 2]], dtype=torch.long)
        with torch.no_grad():
            l1 = orig_model(input_ids=probe_ids, use_cache=False).logits
            l2 = reloaded(input_ids=probe_ids, use_cache=False).logits
        max_abs_logit_diff = float((l1 - l2).abs().max().item())
        if max_abs_logit_diff != 0.0:
            raise RuntimeError(f"Reload logit parity mismatch: {max_abs_logit_diff}")

        release_findings = audit_release_json(release_dir)
        if release_findings:
            raise RuntimeError(release_findings)
        card_tags = check_model_card(release_dir)
        cfg_dict = json.loads((release_dir / "config.json").read_text(encoding="utf-8"))
        expected_tags = card_feature_tags(cfg_dict, optimizer="muon", sparseloco=False)
        if not set(expected_tags).issubset(set(card_tags)):
            raise RuntimeError((expected_tags, card_tags))

        push_proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "orrery" / "push_to_hf.py"),
                "--dir",
                str(release_dir),
                "--repo-id",
                "orrery-test/orrery-zero-smoke",
                "--dry-run",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )

        proof_path = REPO_ROOT / "orrery-zero" / "factory" / "DECONTAMINATION-PROOF-ZERO.json"
        manifest_path = REPO_ROOT / "orrery-zero" / "factory" / "FACTORY-MANIFEST.json"
        ds_dry_run = None
        if DEFAULT_FACTORY_DATA_DIR.is_dir() and proof_path.is_file():
            ds_dry_run = publish_factory_dataset_to_hf(
                DEFAULT_FACTORY_DATA_DIR,
                "orrery-test/orrery-zero-data",
                proof_path=proof_path,
                manifest_path=manifest_path if manifest_path.is_file() else None,
                private=True,
                dry_run=True,
            )
            if ds_dry_run['blocked_hits'] != 0:
                raise RuntimeError("Dataset release has blocked decontamination hits")

        receipt: dict[str, Any] = {
            "schema": "orrery-zero-phase1-smoke-receipt-v2",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "trainer_entrypoint": "orrery.train_lm.main",
            "preset": eff_preset,
            "optimizer": metrics["optimizer"],
            "schedule": metrics["schedule"],
            "device": metrics["device"],
            "device_backend": metrics["device_backend"],
            "deltanet_backend": metrics.get("deltanet_backend"),
            "param_summary": metrics["param_summary"],
            "steps_completed": metrics["steps_completed"],
            "tokens_seen": metrics["tokens_seen"],
            "non_pad_tokens": metrics["non_pad_tokens"],
            "tokens_per_sec": metrics["tokens_per_sec"],
            "warm_tokens_per_sec": metrics["warm_tokens_per_sec"],
            "peak_vram_allocated_mb": metrics["peak_vram_allocated_mb"],
            "initial_val": metrics["initial_val"],
            "final_val": metrics["final_val"],
            "reload_max_abs_logit_diff": max_abs_logit_diff,
            "release_hygiene_findings": release_findings,
            "model_card_tags": card_tags,
            "push_to_hf_dry_run_returncode": int(push_proc.returncode),
            "dataset_dry_run_blocked_hits": ds_dry_run["blocked_hits"] if ds_dry_run else None,
        }
        eff_receipt.parent.mkdir(parents=True, exist_ok=True)
        eff_receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return receipt
    finally:
        if tiny_smoke and orig_tiny:
            train_lm.PRESETS["tiny"] = orig_tiny
        if temp_ctx is not None:
            temp_ctx.cleanup()


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--preset", type=str, default="zero-core-smoke-60m")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--deltanet-backend", type=str, default="auto")
    parser.add_argument("--tokenizer-dir", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--receipt-out", type=Path, default=None)
    parser.add_argument("--tiny-smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="Reload the release through Auto classes with remote code (release-parity check only).")
    args = parser.parse_args(argv)
    res = run_smoke(
        device_spec=args.device,
        preset=args.preset,
        steps=args.steps,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        deltanet_backend=args.deltanet_backend,
        tokenizer_dir=args.tokenizer_dir,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        receipt_out=args.receipt_out,
        tiny_smoke=args.tiny_smoke,
        seed=args.seed,
        trust_remote_code=args.trust_remote_code,
    )
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
