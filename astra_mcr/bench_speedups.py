"""Live RTX 5070 Ti throughput & VRAM benchmark for Astra-MCR speedup stack + 1B/3B/9B sizing.

Measures REAL sustained tokens/sec and peak VRAM on your GPU across:
  1. tiny-hf (68.5M) — new speedup stack (Sparse CPU Engram + Cut-CE + BF16 DeltaNet)
  2. tiny-hf (68.5M) — + torch.compile (Triton/Inductor)
  3. 1b-core (~450M Stage-1 core for Astra-MCR-1B: ~210M VRAM + ~235M CPU Engram, 24 eff layers)
  4. 1b-core + TorchAO FP8 (Blackwell SM 120 native FP8)
Also prints exact parameter breakdowns for all presets (tiny-hf, 1b-core, 1b-hf, 3b-hf, 9b-hf).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from astra_mcr.configuration_astra_mcr import AstraMCRConfig  # noqa: E402
from astra_mcr.modeling_astra_mcr import AstraMCRForCausalLM  # noqa: E402
from astra_mcr.muon import HybridMuonAdamW, core_parameters  # noqa: E402
from astra_mcr.train_lm import PRESETS, maybe_enable_fp8  # noqa: E402


def bench_config(
    label: str,
    preset_name: str,
    seq_len: int = 512,
    batch_size: int = 8,
    grad_accum: int = 2,
    warmup_steps: int = 3,
    meas_steps: int = 10,
    engram_cpu: bool = True,
    grad_ckpt: bool = False,
    use_compile: bool = False,
    use_fp8: bool = False,
    mtp_steps: int = 1,
) -> dict:
    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    cfg_d = dict(PRESETS[preset_name])
    cfg_d["vocab_size"] = 16384
    cfg_d["engram_device"] = "cpu" if engram_cpu else "cuda"
    cfg_d["mtp_steps"] = mtp_steps
    cfg = AstraMCRConfig(**cfg_d)
    model = AstraMCRForCausalLM(cfg).to(device)
    if engram_cpu and model.model.engram is not None:
        model.model.engram.place_table_on_cpu()
    if grad_ckpt:
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable()
        else:
            model.gradient_checkpointing_enable()

    fp8_ok = False
    if use_fp8:
        fp8_ok = maybe_enable_fp8(model)

    if use_compile:
        for grp in (model.model.prelude, model.model.trunk, model.model.coda):
            for i in range(len(grp)):
                grp[i] = torch.compile(grp[i])

    opt = HybridMuonAdamW.from_model(model, adam_lr=6e-4, muon_lr=4e-3)
    clip_p = core_parameters(model)
    x = torch.randint(3, 16000, (batch_size, seq_len), device=device)

    def one_step():
        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=x, labels=x).loss / grad_accum
            loss.backward()
        torch.nn.utils.clip_grad_norm_(clip_p, 1.0)
        opt.step()

    model.train()
    for _ in range(warmup_steps):
        one_step()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    for _ in range(meas_steps):
        one_step()
    torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    tokens = meas_steps * grad_accum * batch_size * seq_len
    tps = tokens / max(dt, 1e-6)
    res = {
        "label": label,
        "preset": preset_name,
        "params": model.parameter_summary(),
        "seq_len": seq_len,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "engram_cpu": engram_cpu,
        "grad_ckpt": grad_ckpt,
        "compile": use_compile,
        "fp8": fp8_ok,
        "mtp_steps": mtp_steps,
        "tokens_per_sec": round(tps, 1),
        "peak_vram_alloc_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1),
        "peak_vram_res_mb": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 1),
        "gpu_opt_mb": round(opt.optimizer_state_bytes("cuda") / (1024 ** 2), 1),
        "hours_per_1B_tokens_1gpu": round(1e9 / max(tps, 1.0) / 3600.0, 2),
        "hours_per_1B_tokens_2gpu_est": round(1e9 / max(tps * 1.4, 1.0) / 3600.0, 2),
    }
    print(
        f"[{label}] {res['tokens_per_sec']:,.0f} tok/s | "
        f"peak VRAM={res['peak_vram_alloc_mb']} MB (res {res['peak_vram_res_mb']} MB) | "
        f"GPU opt={res['gpu_opt_mb']} MB | "
        f"1B tok={res['hours_per_1B_tokens_1gpu']}h (1 GPU) / {res['hours_per_1B_tokens_2gpu_est']}h (2 GPU est)",
        flush=True,
    )
    del model, opt, x
    torch.cuda.empty_cache()
    return res


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Exact parameter counts across all presets (computed on meta device -> 0 RAM!)
    preset_sizes = {}
    for name, cfg_d in PRESETS.items():
        d = dict(cfg_d, vocab_size=16384, mtp_steps=0)
        with torch.device("meta"):
            m = AstraMCRForCausalLM(AstraMCRConfig(**d))
        preset_sizes[name] = m.parameter_summary()
    print("=== Exact Preset Parameter Counts ===", flush=True)
    for name, ps in preset_sizes.items():
        print(f"  {name:8s}: total={ps['total_params']:>13,} | core_vram={ps['core_vram_params']:>12,} | "
              f"engram={ps['engram_table_params']:>12,} | eff_depth={ps['effective_depth_layers']}L", flush=True)

    print("\n=== Live RTX 5070 Ti Speedup Benchmarks ===", flush=True)
    runs = []
    runs.append(bench_config("tiny-hf (v2 sparse-CPU + CutCE + BF16 DeltaNet, no ckpt)", "tiny-hf", batch_size=8, grad_accum=2, grad_ckpt=False, use_compile=False, mtp_steps=1))
    runs.append(bench_config("tiny-hf (+ torch.compile, no ckpt)", "tiny-hf", batch_size=8, grad_accum=2, grad_ckpt=False, use_compile=True, mtp_steps=1))
    runs.append(bench_config("1b-core (G1 Stage-1, BF16 + CutCE + no_ckpt)", "1b-core", batch_size=4, grad_accum=4, grad_ckpt=False, use_compile=False, mtp_steps=1))
    runs.append(bench_config("1b-core (G1 Stage-1, + torch.compile, no_ckpt)", "1b-core", batch_size=4, grad_accum=4, grad_ckpt=False, use_compile=True, mtp_steps=1))
    runs.append(bench_config("1b-core (G1 Stage-1, + FP8 + torch.compile, no_ckpt)", "1b-core", batch_size=4, grad_accum=4, grad_ckpt=False, use_compile=True, use_fp8=True, mtp_steps=1))

    out_path = ROOT / "astra_mcr" / "results" / "speedup_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"preset_sizes": preset_sizes, "runs": runs}, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved benchmark to {out_path}", flush=True)


if __name__ == "__main__":
    main()
