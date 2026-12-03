"""RTX 5070 Ti (SM12.0) benchmark: 3:1 Hybrid (eager, fla, orrery_fused) vs param-matched dense GQA.

Covers K1 (median across >= 5 timed iterations at T in {2048, 4096, 8192, 16384})
and K8 (s135m T=16384 peak training VRAM with & without gradient checkpointing).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import statistics
import sys
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.fused_deltanet import fused_deltanet_backend  # noqa: E402
from orrery.modeling_orrery import (  # noqa: E402
    OrreryForCausalLM,
    set_attention_backend,
    set_deltanet_backend,
)

SEQ_LENGTHS: tuple[int, ...] = (2048, 4096, 8192, 16384)
OUT_JSON = Path(__file__).resolve().parent / "RTX5070TI-HYBRID-BENCH.json"

# Parameter-matched dense GQA intermediate sizes (verified <= 0.25% total param diff vs 3:1 hybrid).
_MATCHED_GQA_INTERMEDIATE: dict[str, int] = {
    "s135m": 2752,  # 151,810,304 params vs 152,169,392 hybrid (-0.24%)
    "1B": 10240,    # 1,104,219,136 params vs 1,105,670,776 hybrid (-0.13%)
}


def build_hybrid_config(scale: str, max_seq_len: int = 16384) -> OrreryConfig:
    if scale == "s135m":
        n_layers = 16
        return OrreryConfig(
            vocab_size=32768,
            hidden_size=768,
            intermediate_size=2304,
            num_prelude_layers=0,
            num_trunk_layers=n_layers,
            num_coda_layers=0,
            num_recursions=1,
            max_recursions=1,
            num_attention_heads=12,
            num_key_value_heads=4,
            deltanet_heads=12,
            deltanet_head_dim=64,
            deltanet_conv_kernel=4,
            deltanet_chunk_size=64,
            deltanet_decay_mode="mamba2",
            trunk_layer_types=["deltanet", "deltanet", "deltanet", "gqa"] * (n_layers // 4),
            use_loop_cond=False,
            use_engram=False,
            num_experts=1,
            max_position_embeddings=max_seq_len,
            logit_softcap=30.0,
            use_chunked_ce=True,
            chunked_ce_size=1024,
            tie_word_embeddings=True,
        )
    if scale == "1B":
        n_layers = 20
        return OrreryConfig(
            vocab_size=32768,
            hidden_size=1536,
            intermediate_size=9216,
            num_prelude_layers=0,
            num_trunk_layers=n_layers,
            num_coda_layers=0,
            num_recursions=1,
            max_recursions=1,
            num_attention_heads=24,
            num_key_value_heads=4,
            deltanet_heads=24,
            deltanet_head_dim=64,
            deltanet_conv_kernel=4,
            deltanet_chunk_size=64,
            deltanet_decay_mode="mamba2",
            trunk_layer_types=["deltanet", "deltanet", "deltanet", "gqa"] * (n_layers // 4),
            use_loop_cond=False,
            use_engram=False,
            num_experts=1,
            max_position_embeddings=max_seq_len,
            logit_softcap=30.0,
            use_chunked_ce=True,
            chunked_ce_size=1024,
            tie_word_embeddings=True,
        )
    raise ValueError(f"Unknown scale {scale!r}; expected 's135m' or '1B'")


def build_dense_gqa_config(scale: str, max_seq_len: int = 16384) -> OrreryConfig:
    hyb = build_hybrid_config(scale, max_seq_len=max_seq_len)
    d = hyb.to_dict()
    d.pop("_name_or_path", None)
    d["trunk_layer_types"] = ["gqa"] * len(hyb.trunk_layer_types)
    d["intermediate_size"] = _MATCHED_GQA_INTERMEDIATE[scale]
    return OrreryConfig(**d)


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _measure_cache_mb(cache: Any) -> tuple[float, float, float]:
    if cache is None:
        return 0.0, 0.0, 0.0
    kv_bytes = sum(
        int(k.numel() * k.element_size() + v.numel() * v.element_size())
        for k, v in getattr(cache, "kv_cache", {}).values()
    )
    dn_bytes = sum(
        int(s.numel() * s.element_size())
        for s in getattr(cache, "delta_state", {}).values()
    )
    dn_bytes += sum(
        int(c.numel() * c.element_size())
        for c in getattr(cache, "conv_state", {}).values()
    )
    mb = 1024.0 * 1024.0
    return round(kv_bytes / mb, 2), round(dn_bytes / mb, 2), round((kv_bytes + dn_bytes) / mb, 2)


def _bench_prefill(
    model: OrreryForCausalLM,
    input_ids: torch.Tensor,
    *,
    warmup: int = 2,
    iters: int = 5,
) -> dict[str, Any]:
    seq_len = int(input_ids.shape[1])
    model.eval()
    _cleanup_cuda()
    try:
        cache = None
        for _ in range(warmup):
            with torch.inference_mode():
                out = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
                cache = getattr(out, "cache", None) or out.past_key_values
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        times_ms: list[float] = []
        for _ in range(iters):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            with torch.inference_mode():
                out = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
                cache = getattr(out, "cache", None) or out.past_key_values
            ev1.record()
            torch.cuda.synchronize()
            times_ms.append(float(ev0.elapsed_time(ev1)))

        med_ms = float(statistics.median(times_ms))
        kv_mb, dn_mb, tot_mb = _measure_cache_mb(cache)
        peak_gb = round(float(torch.cuda.max_memory_allocated()) / (1024.0**3), 3)
        del cache, out
        _cleanup_cuda()
        return {
            "status": "ok",
            "prefill_ms": round(med_ms, 2),
            "prefill_tok_per_sec": round((seq_len * 1000.0) / max(med_ms, 1e-6), 1),
            "kv_cache_mb": kv_mb,
            "deltanet_state_mb": dn_mb,
            "total_cache_mb": tot_mb,
            "prefill_peak_vram_gb": peak_gb,
        }
    except (torch.OutOfMemoryError, RuntimeError) as exc:
        msg = str(exc)
        if not isinstance(exc, torch.OutOfMemoryError) and (
            "out of memory" not in msg.lower() and "cublas_status_internal_error" not in msg.lower()
        ):
            raise
        _cleanup_cuda()
        return {"status": "oom", "error": msg[:160]}


def _bench_train_step(
    model: OrreryForCausalLM,
    input_ids: torch.Tensor,
    *,
    warmup: int = 2,
    iters: int = 5,
    use_grad_ckpt: bool = True,
) -> dict[str, Any]:
    seq_len = int(input_ids.shape[1])
    model.train()
    if use_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.gradient_checkpointing_disable()
    model.zero_grad(set_to_none=True)
    _cleanup_cuda()
    try:
        for _ in range(warmup):
            model.zero_grad(set_to_none=True)
            out = model(input_ids=input_ids, labels=input_ids, use_cache=False)
            out.loss.backward()
            del out
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        times_ms: list[float] = []
        for _ in range(iters):
            model.zero_grad(set_to_none=True)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            out = model(input_ids=input_ids, labels=input_ids, use_cache=False)
            out.loss.backward()
            ev1.record()
            torch.cuda.synchronize()
            times_ms.append(float(ev0.elapsed_time(ev1)))
            del out, ev0, ev1

        med_ms = float(statistics.median(times_ms))
        peak_gb = round(float(torch.cuda.max_memory_allocated()) / (1024.0**3), 3)
        model.zero_grad(set_to_none=True)
        model.gradient_checkpointing_disable()
        _cleanup_cuda()
        return {
            "train_status": "ok",
            "train_step_ms": round(med_ms, 2),
            "train_tok_per_sec": round((seq_len * 1000.0) / max(med_ms, 1e-6), 1),
            "train_peak_vram_gb": peak_gb,
        }
    except (torch.OutOfMemoryError, RuntimeError) as exc:
        msg = str(exc)
        if not isinstance(exc, torch.OutOfMemoryError) and (
            "out of memory" not in msg.lower() and "cublas_status_internal_error" not in msg.lower()
        ):
            raise
        model.zero_grad(set_to_none=True)
        model.gradient_checkpointing_disable()
        _cleanup_cuda()
        return {"train_status": "oom", "train_error": msg[:160]}


def _run_arm_for_seq_lens(
    model: OrreryForCausalLM,
    seq_lengths: tuple[int, ...],
    *,
    scale: str,
    arm: str,
    warmup: int,
    iters: int,
    device: torch.device,
) -> dict[int, dict[str, Any]]:
    per_seq: dict[int, dict[str, Any]] = {}
    for seq_len in seq_lengths:
        torch.manual_seed(42)
        ids = torch.randint(3, int(model.config.vocab_size) - 1, (1, int(seq_len)), device=device)
        pref = _bench_prefill(model, ids, warmup=warmup, iters=iters)
        trn = _bench_train_step(model, ids, warmup=warmup, iters=iters, use_grad_ckpt=True)
        row = {**pref, **trn}
        per_seq[int(seq_len)] = row
        print(
            f"[bench] scale={scale} arm={arm} T={seq_len}: "
            f"prefill={row.get('prefill_ms', row.get('status'))}ms "
            f"train={row.get('train_step_ms', row.get('train_status'))}ms "
            f"tok/s={row.get('train_tok_per_sec', '-')} "
            f"vram={row.get('train_peak_vram_gb', '-')}GB",
            flush=True,
        )
        del ids
        _cleanup_cuda()
    return per_seq


def _speedup(slow_val: Any, fast_val: Any) -> float | None:
    if isinstance(slow_val, (int, float)) and isinstance(fast_val, (int, float)) and fast_val > 0.0:
        return round(float(slow_val) / float(fast_val), 2)
    return None


def _run_k8_memory_proof(device: torch.device) -> dict[str, Any]:
    """Compare s135m T=16384 training peak VRAM (full checkpointed + uncheckpointed + single-layer)."""
    cfg = build_hybrid_config("s135m", max_seq_len=16384)
    model = OrreryForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    set_attention_backend(model, "auto")
    out: dict[str, Any] = {}
    for use_ckpt, seq_len in ((True, 16384), (False, 4096), (False, 8192)):
        tag = f"T{seq_len}_{'ckpt' if use_ckpt else 'nockpt'}"
        ids = torch.randint(3, cfg.vocab_size - 1, (1, seq_len), device=device)
        row: dict[str, Any] = {}
        for arm in ("eager", "fla", "orrery_fused"):
            set_deltanet_backend(model, arm)
            row[arm] = _bench_train_step(model, ids, warmup=1, iters=2, use_grad_ckpt=use_ckpt)
            print(f"[k8] {tag} arm={arm}: {row[arm]}", flush=True)
        out[tag] = row
        del ids
        _cleanup_cuda()

    # Isolated 1-layer uncheckpointed GatedDeltaNetAttention forward+backward peak VRAM at T=16384.
    layer0 = model.model.trunk[0].to(device=device, dtype=torch.bfloat16)
    layer0.train()
    cos_t, sin_t = model.model.rotary_emb(dtype=torch.bfloat16, past_len=0, seq_len=16384, device=device)
    single_row: dict[str, Any] = {}
    for arm in ("eager", "fla", "orrery_fused"):
        set_deltanet_backend(layer0, arm)
        _cleanup_cuda()
        x = torch.randn(1, 16384, cfg.hidden_size, device=device, dtype=torch.bfloat16, requires_grad=True)
        try:
            y, _ = layer0(x, cos=cos_t, sin=sin_t, use_cache=False)
            y.float().square().mean().backward()
            del y
            layer0.zero_grad(set_to_none=True)
            _cleanup_cuda()
            x2 = torch.randn(1, 16384, cfg.hidden_size, device=device, dtype=torch.bfloat16, requires_grad=True)
            y2, _ = layer0(x2, cos=cos_t, sin=sin_t, use_cache=False)
            y2.float().square().mean().backward()
            single_row[arm] = {
                "status": "ok",
                "peak_vram_mb": round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2),
            }
            del y2, x2
        except (torch.OutOfMemoryError, RuntimeError) as exc:
            single_row[arm] = {"status": "oom", "error": str(exc)[:120]}
        layer0.zero_grad(set_to_none=True)
        del x
        _cleanup_cuda()
    out["single_deltanet_layer_T16384_nockpt"] = single_row
    print(f"[k8] single_deltanet_layer_T16384_nockpt: {single_row}", flush=True)
    del cos_t, sin_t, model
    _cleanup_cuda()
    return out


def run_benchmark(
    scales: tuple[str, ...] = ("s135m", "1B"),
    seq_lengths: tuple[int, ...] = SEQ_LENGTHS,
    *,
    warmup: int = 2,
    iters: int = 5,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for bench_rtx5070ti_hybrid.py")
    if iters < 5:
        raise ValueError(f"K1 benchmark requires >= 5 timed iterations, got {iters}")

    device = torch.device("cuda:0")
    report: dict[str, Any] = {
        "schema": "orrery-zero-rtx5070ti-hybrid-bench-v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "fused_deltanet_backend": fused_deltanet_backend(device),
        "dtype": "bfloat16",
        "batch_size": 1,
        "warmup_iters": int(warmup),
        "timed_iters": int(iters),
        "aggregation": "median",
        "seq_lengths": [int(s) for s in seq_lengths],
        "scales": {},
    }

    for scale in scales:
        hyb_cfg = build_hybrid_config(scale, max_seq_len=max(seq_lengths))
        hyb_model = OrreryForCausalLM(hyb_cfg).to(device=device, dtype=torch.bfloat16)
        set_attention_backend(hyb_model, "auto")
        hyb_params = hyb_model.parameter_summary()

        arm_metrics: dict[str, dict[int, dict[str, Any]]] = {}
        for backend_name in ("eager", "fla", "orrery_fused"):
            set_deltanet_backend(hyb_model, backend_name)
            arm_metrics[backend_name] = _run_arm_for_seq_lens(
                hyb_model, seq_lengths, scale=scale, arm=backend_name, warmup=warmup, iters=iters, device=device
            )
        del hyb_model
        _cleanup_cuda()

        gqa_cfg = build_dense_gqa_config(scale, max_seq_len=max(seq_lengths))
        gqa_model = OrreryForCausalLM(gqa_cfg).to(device=device, dtype=torch.bfloat16)
        set_attention_backend(gqa_model, "auto")
        gqa_params = gqa_model.parameter_summary()
        arm_metrics["gqa"] = _run_arm_for_seq_lens(
            gqa_model, seq_lengths, scale=scale, arm="gqa", warmup=warmup, iters=iters, device=device
        )
        del gqa_model
        _cleanup_cuda()

        param_diff_pct = round(
            100.0
            * (int(gqa_params["total_params"]) - int(hyb_params["total_params"]))
            / max(1, int(hyb_params["total_params"])),
            3,
        )

        rows: list[dict[str, Any]] = []
        for s in seq_lengths:
            si = int(s)
            e = arm_metrics["eager"][si]
            f = arm_metrics["fla"][si]
            o = arm_metrics["orrery_fused"][si]
            g = arm_metrics["gqa"][si]
            fla_tps = f.get("train_tok_per_sec")
            orr_tps = o.get("train_tok_per_sec")
            winner = None
            if isinstance(fla_tps, (int, float)) and isinstance(orr_tps, (int, float)):
                winner = "fla" if fla_tps > orr_tps else "orrery_fused"
            rows.append(
                {
                    "seq_len": si,
                    "eager": e,
                    "fla": f,
                    "orrery_fused": o,
                    "gqa": g,
                    "prefill_speedup": _speedup(e.get("prefill_ms"), o.get("prefill_ms")),
                    "train_speedup": _speedup(e.get("train_step_ms"), o.get("train_step_ms")),
                    "prefill_speedup_vs_fla": _speedup(f.get("prefill_ms"), o.get("prefill_ms")),
                    "train_speedup_vs_fla": _speedup(f.get("train_step_ms"), o.get("train_step_ms")),
                    "fla_train_speedup_vs_eager": _speedup(e.get("train_step_ms"), f.get("train_step_ms")),
                    "orrery_fused_vs_gqa_train_speedup": _speedup(g.get("train_step_ms"), o.get("train_step_ms")),
                    "fla_vs_gqa_train_speedup": _speedup(g.get("train_step_ms"), f.get("train_step_ms")),
                    "auto_cuda_winner": winner,
                }
            )

        counts = {
            "deltanet": sum(1 for t in hyb_cfg.trunk_layer_types if t == "deltanet"),
            "gqa": sum(1 for t in hyb_cfg.trunk_layer_types if t == "gqa"),
        }
        report["scales"][scale] = {
            "layer_counts": counts,
            "trunk_layer_types": list(hyb_cfg.trunk_layer_types),
            "hidden_size": hyb_cfg.hidden_size,
            "intermediate_size": hyb_cfg.intermediate_size,
            "num_attention_heads": hyb_cfg.num_attention_heads,
            "num_key_value_heads": hyb_cfg.num_key_value_heads,
            "deltanet_heads": hyb_cfg.deltanet_heads,
            "deltanet_head_dim": hyb_cfg.deltanet_head_dim,
            "deltanet_chunk_size": hyb_cfg.deltanet_chunk_size,
            "param_summary": hyb_params,
            "gqa_matched": {
                "intermediate_size": gqa_cfg.intermediate_size,
                "param_summary": gqa_params,
                "param_diff_pct": param_diff_pct,
            },
            "results": rows,
        }

    if "s135m" in scales:
        report["k8_memory_proof"] = _run_k8_memory_proof(device)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 3:1 Hybrid (eager, fla, orrery_fused) vs dense GQA")
    parser.add_argument("--out", type=Path, default=OUT_JSON)
    parser.add_argument("--scales", nargs="+", default=["s135m", "1B"], choices=["s135m", "1B"])
    parser.add_argument("--seq-lengths", nargs="+", type=int, default=list(SEQ_LENGTHS))
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    args = parser.parse_args()

    res = run_benchmark(
        tuple(args.scales),
        tuple(args.seq_lengths),
        warmup=int(args.warmup),
        iters=int(args.iters),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
