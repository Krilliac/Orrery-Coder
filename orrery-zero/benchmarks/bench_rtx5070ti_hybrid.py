"""RTX 5070 Ti 3:1 Hybrid Benchmark: eager `_chunkwise_parallel` vs `orrery_fused`.

Measures prefill latency (ms), cache footprint (KV + DeltaNet state MB), training
throughput (tok/s with gradient checkpointing + BF16), and peak allocated VRAM (GB)
across T in (1024, 2048, 4096, 8192, 16384) for both `s135m` (16L 12x deltanet + 4x gqa)
and `1B` (20L 15x deltanet + 5x gqa) 3:1 hybrid models.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch

REPO = Path(__file__).resolve().parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.fused_deltanet import fused_deltanet_backend  # noqa: E402
from orrery.modeling_orrery import (  # noqa: E402
    OrreryForCausalLM,
    set_attention_backend,
    set_deltanet_backend,
)
from orrery.v3_core import build_v3_hybrid_layer_types  # noqa: E402

SEQ_LENGTHS: tuple[int, ...] = (1024, 2048, 4096, 8192, 16384)
OUT_JSON = Path(__file__).resolve().with_name("RTX5070TI-HYBRID-BENCH.json")


def build_hybrid_config(scale: str, max_seq_len: int = 16384) -> OrreryConfig:
    if scale == "s135m":
        return OrreryConfig(
            vocab_size=32768,
            hidden_size=768,
            intermediate_size=2304,
            num_prelude_layers=0,
            num_trunk_layers=16,
            num_coda_layers=0,
            num_recursions=1,
            max_recursions=1,
            num_attention_heads=12,
            num_key_value_heads=4,
            head_dim=64,
            deltanet_heads=12,
            deltanet_head_dim=64,
            deltanet_chunk_size=64,
            deltanet_decay_mode="mamba2",
            trunk_layer_types=build_v3_hybrid_layer_types(16, ratio=3),  # 12x deltanet + 4x gqa
            max_position_embeddings=max_seq_len,
            logit_softcap=30.0,
            use_chunked_ce=True,
            chunked_ce_size=1024,
            use_engram=False,
            num_experts=1,
            tie_word_embeddings=True,
        )
    if scale == "1B":
        return OrreryConfig(
            vocab_size=32768,
            hidden_size=1536,
            intermediate_size=9216,
            num_prelude_layers=0,
            num_trunk_layers=20,
            num_coda_layers=0,
            num_recursions=1,
            max_recursions=1,
            num_attention_heads=24,
            num_key_value_heads=4,
            head_dim=64,
            deltanet_heads=24,
            deltanet_head_dim=64,
            deltanet_chunk_size=64,
            deltanet_decay_mode="mamba2",
            trunk_layer_types=build_v3_hybrid_layer_types(20, ratio=3),  # 15x deltanet + 5x gqa
            max_position_embeddings=max_seq_len,
            logit_softcap=30.0,
            use_chunked_ce=True,
            chunked_ce_size=1024,
            use_engram=False,
            num_experts=1,
            tie_word_embeddings=True,
        )
    raise ValueError(f"Unknown scale {scale!r}; expected 's135m' or '1B'")


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _bench_prefill(
    model: OrreryForCausalLM,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
    *,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    _cleanup_cuda()
    torch.cuda.reset_peak_memory_stats(device)
    model.eval()
    x = torch.randint(3, vocab_size - 1, (1, seq_len), device=device, dtype=torch.long)
    try:
        kv_mb = 0.0
        dn_mb = 0.0
        for _ in range(warmup):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                out = model(input_ids=x, use_cache=True, logits_to_keep=1, return_dict=True)
            del out
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        times_ms: list[float] = []
        for idx in range(iters):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                out = model(input_ids=x, use_cache=True, logits_to_keep=1, return_dict=True)
            torch.cuda.synchronize(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
            if idx == iters - 1:
                c = out.past_key_values
                kv_bytes = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in c.kv_cache.values())
                dn_bytes = sum(s.numel() * s.element_size() for s in c.delta_state.values()) + sum(
                    cv.numel() * cv.element_size() for cv in c.conv_state.values()
                )
                kv_mb = round(kv_bytes / (1024**2), 2)
                dn_mb = round(dn_bytes / (1024**2), 2)
                del c
            del out
        peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
        med_ms = sorted(times_ms)[len(times_ms) // 2]
        return {
            "status": "ok",
            "prefill_ms": round(med_ms, 2),
            "kv_cache_mb": kv_mb,
            "deltanet_state_mb": dn_mb,
            "total_cache_mb": round(kv_mb + dn_mb, 2),
            "prefill_peak_vram_gb": peak_gb,
        }
    except torch.cuda.OutOfMemoryError:
        return {"status": "oom", "prefill_ms": None, "prefill_peak_vram_gb": None}
    finally:
        del x
        _cleanup_cuda()


def _bench_train_step(
    model: OrreryForCausalLM,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
    *,
    warmup: int,
    iters: int,
) -> dict[str, Any]:
    _cleanup_cuda()
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    x = torch.randint(3, vocab_size - 1, (1, seq_len), device=device, dtype=torch.long)
    try:
        for _ in range(warmup):
            model.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                loss = model(input_ids=x, labels=x, use_cache=False).loss
            loss.backward()
            del loss
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        times_s: list[float] = []
        for _ in range(iters):
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                loss = model(input_ids=x, labels=x, use_cache=False).loss
            loss.backward()
            torch.cuda.synchronize(device)
            times_s.append(time.perf_counter() - t0)
            del loss
        peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
        med_s = sorted(times_s)[len(times_s) // 2]
        return {
            "status": "ok",
            "train_step_ms": round(med_s * 1000.0, 2),
            "train_tok_per_sec": round(seq_len / med_s, 1),
            "train_peak_vram_gb": peak_gb,
        }
    except torch.cuda.OutOfMemoryError:
        return {"status": "oom", "train_step_ms": None, "train_tok_per_sec": None, "train_peak_vram_gb": None}
    finally:
        model.zero_grad(set_to_none=True)
        model.gradient_checkpointing_disable()
        del x
        _cleanup_cuda()


def run_benchmark(scales: tuple[str, ...] = ("s135m", "1B"), seq_lengths: tuple[int, ...] = SEQ_LENGTHS) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required to run bench_rtx5070ti_hybrid.py")
    device = torch.device("cuda:0")
    torch.manual_seed(20261203)
    torch.cuda.manual_seed_all(20261203)

    report: dict[str, Any] = {
        "schema": "orrery-zero-rtx5070ti-hybrid-bench-v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "fused_deltanet_backend": fused_deltanet_backend(device),
        "dtype": "bfloat16",
        "batch_size": 1,
        "seq_lengths": list(seq_lengths),
        "scales": {},
    }

    for scale in scales:
        cfg = build_hybrid_config(scale, max_seq_len=max(seq_lengths))
        model = OrreryForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
        set_attention_backend(model, "auto")
        param_summary = model.parameter_summary()

        layer_types = list(cfg.trunk_layer_types)
        n_dn = sum(1 for t in layer_types if t == "deltanet")
        n_gqa = sum(1 for t in layer_types if t == "gqa")

        scale_rows: list[dict[str, Any]] = []
        for seq_len in seq_lengths:
            is_slow_eager = (seq_len >= 8192) or (scale == "1B" and seq_len >= 4096)
            eager_warmup = 1 if is_slow_eager else 2
            eager_iters = 2 if is_slow_eager else 3
            fused_warmup = 2
            fused_iters = 4

            row: dict[str, Any] = {"seq_len": seq_len}
            for backend_name in ("eager", "orrery_fused"):
                set_deltanet_backend(model, backend_name)
                w = eager_warmup if backend_name == "eager" else fused_warmup
                it = eager_iters if backend_name == "eager" else fused_iters
                pre = _bench_prefill(model, seq_len, cfg.vocab_size, device, warmup=w, iters=it)
                trn = _bench_train_step(model, seq_len, cfg.vocab_size, device, warmup=w, iters=it)
                row[backend_name] = {
                    **pre,
                    "train_status": trn["status"],
                    "train_step_ms": trn["train_step_ms"],
                    "train_tok_per_sec": trn["train_tok_per_sec"],
                    "train_peak_vram_gb": trn["train_peak_vram_gb"],
                }

            ep = row["eager"].get("prefill_ms")
            fp = row["orrery_fused"].get("prefill_ms")
            et = row["eager"].get("train_tok_per_sec")
            ft = row["orrery_fused"].get("train_tok_per_sec")
            row["prefill_speedup"] = round(ep / fp, 2) if (ep and fp) else None
            row["train_speedup"] = round(ft / et, 2) if (et and ft) else None
            scale_rows.append(row)
            print(
                f"[{scale} {n_dn}dn+{n_gqa}gqa T={seq_len:5d}] "
                f"prefill: eager={ep}ms vs fused={fp}ms ({row['prefill_speedup']}x) | "
                f"train: eager={et} tok/s vs fused={ft} tok/s ({row['train_speedup']}x) | "
                f"peak VRAM train={row['orrery_fused'].get('train_peak_vram_gb')} GB",
                flush=True,
            )

        report["scales"][scale] = {
            "layer_counts": {"deltanet": n_dn, "gqa": n_gqa},
            "trunk_layer_types": layer_types,
            "hidden_size": cfg.hidden_size,
            "intermediate_size": cfg.intermediate_size,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "deltanet_heads": cfg.deltanet_heads,
            "deltanet_head_dim": cfg.deltanet_head_dim,
            "deltanet_chunk_size": cfg.deltanet_chunk_size,
            "param_summary": param_summary,
            "results": scale_rows,
        }
        del model
        _cleanup_cuda()

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Orrery 3:1 hybrid eager vs fused on RTX 5070 Ti.")
    parser.add_argument("--out", type=Path, default=OUT_JSON)
    args = parser.parse_args()

    report = run_benchmark()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, args.out)
    print(f"Saved benchmark report -> {args.out}")


if __name__ == "__main__":
    main()
