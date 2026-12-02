"""Interactive decode latency benchmark on RTX 5070 Ti for Astra-MCR.

Measures:
  - TTFT (time to first token, ms) via prefill + argmax of first generated token
  - Median and p95 ms/tok across 64 single-token autoregressive decode steps
  - Batch 1 and Batch 4 across prompt lengths 64, 256, 512 (reporting padding status explicitly)
  - Fused Triton single-token DeltaNet (`force_recurrent=False` -> `fused_recurrent_gated_delta_rule`)
    vs eager PyTorch step recurrence (`force_recurrent=True` -> `_step_recurrent`)
  - Both `tiny-hf` and `1b-core` presets, plus numerical parity verification and optional
    CPU-offloaded Engram decode check.

Saves structured JSON to `astra_mcr/results/experiments/decode_bench.json`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from astra_mcr import modeling_astra_mcr as m_mod  # noqa: E402
from astra_mcr.configuration_astra_mcr import AstraMCRConfig  # noqa: E402
from astra_mcr.modeling_astra_mcr import AstraMCRCache, AstraMCRForCausalLM  # noqa: E402
from astra_mcr.train_lm import PRESETS  # noqa: E402


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_versions() -> dict[str, Any]:
    out: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    for mod_name in ("triton", "fla", "transformers", "torchao"):
        try:
            mod = __import__(mod_name)
            out[mod_name] = getattr(mod, "__version__", "installed")
        except Exception:
            out[mod_name] = None
    return out


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (pct / 100.0) * (len(xs) - 1)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def move_model_for_inference(
    model: AstraMCRForCausalLM,
    device: torch.device,
    dtype: torch.dtype,
    engram_device: str,
) -> AstraMCRForCausalLM:
    """Move model to inference device/dtype without GPU round-trip for CPU Engram table."""
    engram = getattr(model.model, "engram", None)
    if engram_device == "cpu" and engram is not None:
        saved_table = engram.table
        engram._modules["table"] = None
        try:
            model.to(device=device, dtype=dtype)
        finally:
            engram._modules["table"] = saved_table
        if engram.table.weight.device.type != "cpu":
            engram.table = engram.table.to(device="cpu")
    else:
        model.to(device=device, dtype=dtype)
    model.eval()
    return model


def build_model(
    preset_name: str,
    device: torch.device,
    dtype: torch.dtype,
    engram_device: str,
    vocab_size: int = 16384,
    seed: int = 42,
) -> AstraMCRForCausalLM:
    torch.manual_seed(seed)
    cfg_d = dict(PRESETS[preset_name])
    cfg_d["vocab_size"] = vocab_size
    cfg_d["mtp_steps"] = 0
    cfg_d["engram_device"] = engram_device
    cfg_d["use_chunked_ce"] = False
    cfg = AstraMCRConfig(**cfg_d)
    model = AstraMCRForCausalLM(cfg)
    return move_model_for_inference(model, device=device, dtype=dtype, engram_device=engram_device)


def detect_kernel_availability() -> dict[str, bool]:
    return {
        "fla_chunk_gdn": getattr(m_mod, "_FLA_CHUNK_GDN", None) is not None,
        "fla_recurrent_gdn": getattr(m_mod, "_FLA_RECURRENT_GDN", None) is not None,
        "fla_flce": getattr(m_mod, "_FLA_FLCE", None) is not None,
    }


@torch.inference_mode()
def verify_decode_parity(
    model: AstraMCRForCausalLM,
    device: torch.device,
    prompt_len: int = 64,
    decode_steps: int = 8,
) -> dict[str, Any]:
    """Verify fused recurrent decode matches eager _step_recurrent on identical prefilled cache."""
    torch.manual_seed(123)
    prompt = torch.randint(3, min(16000, model.config.vocab_size - 1), (1, prompt_len), device=device)

    def _run(decode_force_recurrent: bool) -> tuple[torch.Tensor, list[torch.Tensor], list[int]]:
        cache = AstraMCRCache()
        out = model(
            input_ids=prompt,
            past_key_values=cache,
            use_cache=True,
            force_recurrent=False,
            return_logits=True,
        )
        prefill_last = out.logits[:, -1, :].float().clone()
        tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        step_logits = []
        toks = [int(tok.item())]
        for _ in range(decode_steps):
            out = model(
                input_ids=tok,
                past_key_values=cache,
                use_cache=True,
                force_recurrent=decode_force_recurrent,
                return_logits=True,
            )
            step_logits.append(out.logits[:, -1, :].float().clone())
            tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            toks.append(int(tok.item()))
        return prefill_last, step_logits, toks

    p_fused, l_fused, t_fused = _run(False)
    p_eager, l_eager, t_eager = _run(True)

    prefill_diff = float((p_fused - p_eager).abs().max().item())
    step_diffs = [float((a - b).abs().max().item()) for a, b in zip(l_fused, l_eager)]
    argmax_matches = sum(1 for a, b in zip(t_fused, t_eager) if a == b)
    return {
        "prompt_len": prompt_len,
        "decode_steps": decode_steps,
        "prefill_max_abs_diff": round(prefill_diff, 6),
        "decode_max_abs_diff": round(max(step_diffs) if step_diffs else 0.0, 6),
        "decode_mean_abs_diff": round(statistics.mean(step_diffs) if step_diffs else 0.0, 6),
        "argmax_exact_matches": argmax_matches,
        "argmax_total": len(t_fused),
    }


@torch.inference_mode()
def run_decode_cell(
    model: AstraMCRForCausalLM,
    preset_name: str,
    mode_label: str,
    decode_force_recurrent: bool,
    batch_size: int,
    prompt_len: int,
    decode_steps: int,
    trials: int,
    warmup_tokens: int,
    device: torch.device,
    engram_device: str,
    kernels: dict[str, bool],
    attention_mask: torch.Tensor | None = None,
    padding_status: str = "unpadded_uniform (attention_mask=None)",
) -> dict[str, Any]:
    torch.manual_seed(42 + batch_size * 1000 + prompt_len)
    prompt = torch.randint(3, min(16000, model.config.vocab_size - 1), (batch_size, prompt_len), device=device)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device=device)

    expected_decode_kernel = (
        "fla.fused_recurrent_gated_delta_rule"
        if (not decode_force_recurrent and kernels["fla_recurrent_gdn"] and device.type == "cuda")
        else "eager._step_recurrent"
    )

    def _run_one(n_decode: int) -> tuple[float, list[float]]:
        cache = AstraMCRCache()
        cur_mask = attention_mask
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        out = model(
            input_ids=prompt,
            attention_mask=cur_mask,
            past_key_values=cache,
            use_cache=True,
            force_recurrent=False,
            return_logits=True,
        )
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize(device)
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        step_ms: list[float] = []
        ones_col = torch.ones((batch_size, 1), device=device, dtype=cur_mask.dtype) if cur_mask is not None else None
        for _ in range(n_decode):
            if cur_mask is not None and ones_col is not None:
                cur_mask = torch.cat([cur_mask, ones_col], dim=1)
            torch.cuda.synchronize(device)
            ts = time.perf_counter()
            out = model(
                input_ids=next_tok,
                attention_mask=cur_mask,
                past_key_values=cache,
                use_cache=True,
                force_recurrent=decode_force_recurrent,
                return_logits=True,
            )
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            torch.cuda.synchronize(device)
            step_ms.append((time.perf_counter() - ts) * 1000.0)
        return ttft_ms, step_ms

    # Warmup (compiles/caches Triton kernels and warms allocator)
    torch.cuda.synchronize(device)
    tw0 = time.perf_counter()
    _run_one(warmup_tokens)
    torch.cuda.synchronize(device)
    warmup_ms = (time.perf_counter() - tw0) * 1000.0

    torch.cuda.reset_peak_memory_stats(device)
    ttft_samples: list[float] = []
    all_decode_ms: list[float] = []
    per_trial_medians: list[float] = []

    for _ in range(trials):
        ttft_ms, step_ms = _run_one(decode_steps)
        ttft_samples.append(ttft_ms)
        all_decode_ms.extend(step_ms)
        per_trial_medians.append(statistics.median(step_ms))

    med_ms = statistics.median(all_decode_ms)
    p95_ms = percentile(all_decode_ms, 95.0)
    mean_ms = statistics.mean(all_decode_ms)
    peak_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    peak_res = torch.cuda.max_memory_reserved(device) / (1024 ** 2)

    rec = {
        "preset": preset_name,
        "mode": mode_label,
        "engram_device": engram_device,
        "batch_size": batch_size,
        "prompt_len": prompt_len,
        "decode_steps": decode_steps,
        "trials": trials,
        "padding_status": padding_status,
        "prefill_force_recurrent": False,
        "decode_force_recurrent": decode_force_recurrent,
        "expected_decode_kernel": expected_decode_kernel,
        "warmup_ms": round(warmup_ms, 2),
        "ttft_ms_median": round(statistics.median(ttft_samples), 3),
        "ttft_ms_mean": round(statistics.mean(ttft_samples), 3),
        "ttft_ms_p95": round(percentile(ttft_samples, 95.0), 3),
        "ttft_ms_trials": [round(x, 3) for x in ttft_samples],
        "decode_ms_per_tok_median": round(med_ms, 3),
        "decode_ms_per_tok_p95": round(p95_ms, 3),
        "decode_ms_per_tok_mean": round(mean_ms, 3),
        "decode_ms_per_tok_min": round(min(all_decode_ms), 3),
        "decode_ms_per_tok_max": round(max(all_decode_ms), 3),
        "decode_trial_medians_ms": [round(x, 3) for x in per_trial_medians],
        "decode_tok_per_sec_per_seq": round(1000.0 / max(med_ms, 1e-6), 2),
        "decode_total_tok_per_sec": round(batch_size * 1000.0 / max(med_ms, 1e-6), 2),
        "peak_vram_alloc_mb": round(peak_alloc, 1),
        "peak_vram_res_mb": round(peak_res, 1),
    }
    print(
        f"[{preset_name:7s} | {mode_label:15s} | eng={engram_device:4s} | B={batch_size} P={prompt_len:3d} | {padding_status.split()[0]}] "
        f"TTFT={rec['ttft_ms_median']:6.2f} ms | "
        f"decode med={rec['decode_ms_per_tok_median']:5.2f} ms/tok (p95={rec['decode_ms_per_tok_p95']:5.2f}) | "
        f"{rec['decode_tok_per_sec_per_seq']:6.1f} tok/s/seq ({rec['decode_total_tok_per_sec']:6.1f} tot) | "
        f"VRAM={rec['peak_vram_alloc_mb']:.0f} MB",
        flush=True,
    )
    return rec


def build_speedup_summary(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, str, int, int, str], dict[str, dict[str, Any]]] = {}
    for r in results:
        key = (r["preset"], r["engram_device"], r["batch_size"], r["prompt_len"], r["padding_status"])
        by_key.setdefault(key, {})[r["mode"]] = r

    summary = []
    for key, pair in by_key.items():
        if "fused_recurrent" in pair and "eager_recurrent" in pair:
            f = pair["fused_recurrent"]
            e = pair["eager_recurrent"]
            summary.append(
                {
                    "preset": key[0],
                    "engram_device": key[1],
                    "batch_size": key[2],
                    "prompt_len": key[3],
                    "padding_status": key[4],
                    "fused_median_ms": f["decode_ms_per_tok_median"],
                    "eager_median_ms": e["decode_ms_per_tok_median"],
                    "median_speedup_x": round(
                        e["decode_ms_per_tok_median"] / max(f["decode_ms_per_tok_median"], 1e-6), 3
                    ),
                    "fused_p95_ms": f["decode_ms_per_tok_p95"],
                    "eager_p95_ms": e["decode_ms_per_tok_p95"],
                    "p95_speedup_x": round(
                        e["decode_ms_per_tok_p95"] / max(f["decode_ms_per_tok_p95"], 1e-6), 3
                    ),
                    "ttft_ms_median": f["ttft_ms_median"],
                }
            )
    return summary


def print_markdown_table(summary: list[dict[str, Any]]) -> None:
    print("\n### Decode Latency Summary (`fused_recurrent` vs `eager._step_recurrent`)\n", flush=True)
    print(
        "| Model | Engram | Batch | Prompt | Padding | TTFT (ms) | Fused med / p95 (ms/tok) | Eager med / p95 (ms/tok) | Speedup (med / p95) |",
        flush=True,
    )
    print("|---|---|---:|---:|---|---:|---:|---:|---:|", flush=True)
    for row in summary:
        pad_short = row["padding_status"].split()[0]
        print(
            f"| `{row['preset']}` | `{row['engram_device']}` | {row['batch_size']} | {row['prompt_len']} | `{pad_short}` "
            f"| {row['ttft_ms_median']:.2f} "
            f"| {row['fused_median_ms']:.2f} / {row['fused_p95_ms']:.2f} "
            f"| {row['eager_median_ms']:.2f} / {row['eager_p95_ms']:.2f} "
            f"| **{row['median_speedup_x']:.2f}x** / {row['p95_speedup_x']:.2f}x |",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="tiny-hf,1b-core")
    parser.add_argument("--batches", default="1,4")
    parser.add_argument("--prompt-lens", default="64,256,512")
    parser.add_argument("--gen-tokens", type=int, default=64)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--warmup-tokens", type=int, default=8)
    parser.add_argument("--engram-device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--skip-cpu-engram-spotcheck", action="store_true")
    parser.add_argument("--skip-padded-check", action="store_true")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "astra_mcr" / "results" / "experiments" / "decode_bench.json",
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("bench_decode.py requires a CUDA GPU (RTX 5070 Ti).")

    device = torch.device("cuda")
    dtype = torch.bfloat16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    pkg_dir = ROOT / "astra_mcr"
    kernels = detect_kernel_availability()
    presets = [s.strip() for s in args.models.split(",") if s.strip()]
    batches = [int(s.strip()) for s in args.batches.split(",") if s.strip()]
    prompt_lens = [int(s.strip()) for s in args.prompt_lens.split(",") if s.strip()]

    props = torch.cuda.get_device_properties(0)
    provenance = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_total_vram_mb": round(props.total_memory / (1024 ** 2), 1),
        "versions": collect_versions(),
        "kernel_availability": kernels,
        "model_dtype": str(dtype),
        "default_engram_device": args.engram_device,
        "source_sha256": {
            "modeling_astra_mcr.py": sha256_file(pkg_dir / "modeling_astra_mcr.py"),
            "configuration_astra_mcr.py": sha256_file(pkg_dir / "configuration_astra_mcr.py"),
            "bench_decode.py": sha256_file(pkg_dir / "bench_decode.py"),
        },
    }

    print(
        f"=== Astra-MCR Decode Benchmark on {provenance['gpu_name']} "
        f"(FLA chunk={kernels['fla_chunk_gdn']}, FLA recurrent={kernels['fla_recurrent_gdn']}) ===",
        flush=True,
    )

    results: list[dict[str, Any]] = []
    parity_checks: dict[str, Any] = {}
    param_summaries: dict[str, Any] = {}

    for preset_name in presets:
        print(f"\n--- Loading {preset_name} (dtype=bfloat16, engram={args.engram_device}) ---", flush=True)
        model = build_model(preset_name, device=device, dtype=dtype, engram_device=args.engram_device)
        param_summaries[preset_name] = model.parameter_summary()
        parity_checks[preset_name] = verify_decode_parity(model, device=device)
        print(f"Parity ({preset_name}): {parity_checks[preset_name]}", flush=True)

        for bsz in batches:
            for plen in prompt_lens:
                for mode_label, force_rec in (("fused_recurrent", False), ("eager_recurrent", True)):
                    rec = run_decode_cell(
                        model=model,
                        preset_name=preset_name,
                        mode_label=mode_label,
                        decode_force_recurrent=force_rec,
                        batch_size=bsz,
                        prompt_len=plen,
                        decode_steps=args.gen_tokens,
                        trials=args.trials,
                        warmup_tokens=args.warmup_tokens,
                        device=device,
                        engram_device=args.engram_device,
                        kernels=kernels,
                        attention_mask=None,
                        padding_status="unpadded_uniform (attention_mask=None)",
                    )
                    results.append(rec)

        # Optional padded Batch-4 spot check (left-padded mixed lengths [64, 128, 192, 256])
        if not args.skip_padded_check and 4 in batches and 256 in prompt_lens:
            mask = torch.zeros((4, 256), dtype=torch.long)
            for row_i, valid_len in enumerate((64, 128, 192, 256)):
                mask[row_i, 256 - valid_len :] = 1
            for mode_label, force_rec in (("fused_recurrent", False), ("eager_recurrent", True)):
                try:
                    rec = run_decode_cell(
                        model=model,
                        preset_name=preset_name,
                        mode_label=mode_label,
                        decode_force_recurrent=force_rec,
                        batch_size=4,
                        prompt_len=256,
                        decode_steps=args.gen_tokens,
                        trials=args.trials,
                        warmup_tokens=args.warmup_tokens,
                        device=device,
                        engram_device=args.engram_device,
                        kernels=kernels,
                        attention_mask=mask,
                        padding_status="left_padded_mixed_64_128_192_256 (explicit 2D attention_mask)",
                    )
                    results.append(rec)
                except Exception as exc:
                    results.append(
                        {
                            "preset": preset_name,
                            "mode": mode_label,
                            "engram_device": args.engram_device,
                            "batch_size": 4,
                            "prompt_len": 256,
                            "padding_status": "left_padded_mixed_64_128_192_256 (explicit 2D attention_mask)",
                            "error": repr(exc),
                        }
                    )

        del model
        gc.collect()
        torch.cuda.empty_cache()

        # Optional CPU-offloaded Engram spot check on 1b-core (B=1, P=256)
        if not args.skip_cpu_engram_spotcheck and args.engram_device == "cuda" and preset_name == "1b-core":
            print(f"\n--- Spot check {preset_name} with CPU-offloaded Engram (B=1, P=256) ---", flush=True)
            cpu_model = build_model(preset_name, device=device, dtype=dtype, engram_device="cpu")
            for mode_label, force_rec in (("fused_recurrent", False), ("eager_recurrent", True)):
                rec = run_decode_cell(
                    model=cpu_model,
                    preset_name=preset_name,
                    mode_label=mode_label,
                    decode_force_recurrent=force_rec,
                    batch_size=1,
                    prompt_len=256,
                    decode_steps=args.gen_tokens,
                    trials=args.trials,
                    warmup_tokens=args.warmup_tokens,
                    device=device,
                    engram_device="cpu",
                    kernels=kernels,
                    attention_mask=None,
                    padding_status="unpadded_uniform (attention_mask=None)",
                )
                results.append(rec)
            del cpu_model
            gc.collect()
            torch.cuda.empty_cache()

    speedup_summary = build_speedup_summary([r for r in results if "error" not in r])
    print_markdown_table(speedup_summary)

    payload = {
        "provenance": provenance,
        "param_summaries": param_summaries,
        "parity_checks": parity_checks,
        "results": results,
        "speedup_summary": speedup_summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = args.out.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(args.out)
    print(f"\nSaved decode benchmark to {args.out}", flush=True)


if __name__ == "__main__":
    main()
