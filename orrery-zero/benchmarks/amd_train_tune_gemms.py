"""Offline ROCm TunableOp GEMM/ScaledGEMM/BMM tuner for Orrery 1B (zero-core-1b-gqa) on RX 9060 XT (gfx1200).

Tunes all forward + backward OCP FP8 tensorwise shapes (e4m3fn x e4m3fn AND e5m2 x e4m3fn),
BF16 chunked LM-head shapes (C=512, 1024), and BF16 Muon Newton-Schulz mm/bmm shapes, then
writes a single verified CSV loadable via `torch.cuda.tunable.read_file(path)`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "orrery-zero/benchmarks"))
from amd_train_bench import (  # noqa: E402
    _rocm_env,
    _run_with_egpu_retry,
    _wait_for_d3hot_quiet,
    _wrap_egpu_cmd,
    check_egpu_guard,
    gpu_lock,
)


def _bench_ms(fn, warmup: int = 5, iters: int = 15) -> float:
    for _ in range(warmup):
        fn()
    torch = sys.modules["torch"]
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(iters):
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    return statistics.median(ts)


def _run_inner(args: argparse.Namespace) -> int:
    import torch

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    arch = str(getattr(props, "gcnArchName", "")).split(":", 1)[0]
    assert arch == "gfx1200", f"Expected gfx1200, got {arch}"

    tunable = torch.cuda.tunable
    tunable.enable(True)
    tunable.set_max_tuning_duration(int(args.max_tuning_ms))
    tunable.set_max_tuning_iterations(int(args.max_tuning_iters))

    out_csv = Path(args.out_csv).resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    try:
        tunable.set_filename(str(out_csv), insert_device_ordinal=False)
    except TypeError:
        tunable.set_filename(str(out_csv))

    if args.seed_csv and Path(args.seed_csv).is_file():
        tunable.read_file(str(Path(args.seed_csv).resolve()))
        print(f"[tune] Seeded {len(tunable.get_results())} entries from {args.seed_csv}", flush=True)

    # Build op list: (name, flops, callable_factory)
    s1 = torch.tensor(1.0, device=device, dtype=torch.float32)

    def make_fp8(m: int, k: int, n: int, dt_a: torch.dtype, dt_b: torch.dtype):
        a = torch.randn((m, k), device=device, dtype=torch.bfloat16).to(dt_a)
        b = torch.randn((n, k), device=device, dtype=torch.bfloat16).to(dt_b)
        bt = b.t()

        def run():
            return torch._scaled_mm(a, bt, scale_a=s1, scale_b=s1, out_dtype=torch.bfloat16, use_fast_accum=True)

        return run, (a, b)

    def make_bf16_mm(m: int, k: int, n: int, trans_a: bool = False, trans_b: bool = False, addmm: bool = False):
        a = torch.randn((k, m) if trans_a else (m, k), device=device, dtype=torch.bfloat16)
        b = torch.randn((n, k) if trans_b else (k, n), device=device, dtype=torch.bfloat16)
        a_op = a.t() if trans_a else a
        b_op = b.t() if trans_b else b
        c = torch.zeros((m, n), device=device, dtype=torch.bfloat16) if addmm else None

        def run():
            if addmm:
                return c.addmm_(a_op, b_op)
            return torch.mm(a_op, b_op)

        return run, (a, b, c)

    def make_bf16_bmm(bsz: int, m: int, k: int, n: int, trans_b: bool = False):
        a = torch.randn((bsz, m, k), device=device, dtype=torch.bfloat16)
        b = torch.randn((bsz, n, k) if trans_b else (bsz, k, n), device=device, dtype=torch.bfloat16)
        b_op = b.transpose(-2, -1) if trans_b else b

        def run():
            return torch.bmm(a, b_op)

        return run, (a, b)

    specs: list[tuple[str, float, Any]] = []
    batch_ms = [int(x) for x in args.m_list.split(",") if x.strip()]

    for M in batch_ms:
        # Forward e4m3 x e4m3
        for tag, K, N in [("qkv_fwd", 2048, 3072), ("o_fwd", 2048, 2048), ("gu_fwd", 2048, 11264), ("down_fwd", 5632, 2048)]:
            specs.append((f"fp8_{tag}_M{M}", 2.0 * M * K * N, lambda M=M, K=K, N=N: make_fp8(M, K, N, torch.float8_e4m3fn, torch.float8_e4m3fn)))
        # Backward dX/dW e5m2 x e4m3: skipped by default because PyTorch 2.14.0+rocm10.1.0
        # ScaledGemmTunableOp silently swaps A/B dtypes for mixed e5m2 x e4m3fn (rel_err ~0.80).
        if args.allow_mixed_fp8:
            for tag, K, N in [("qkv_dx", 3072, 2048), ("o_dx", 2048, 2048), ("gu_dx", 11264, 2048), ("down_dx", 2048, 5632)]:
                specs.append((f"fp8_{tag}_M{M}", 2.0 * M * K * N, lambda M=M, K=K, N=N: make_fp8(M, K, N, torch.float8_e5m2, torch.float8_e4m3fn)))
            for tag, Mo, No in [("qkv_dw", 3072, 2048), ("o_dw", 2048, 2048), ("gu_dw", 11264, 2048), ("down_dw", 2048, 5632)]:
                specs.append((f"fp8_{tag}_K{M}", 2.0 * Mo * M * No, lambda Mo=Mo, M=M, No=No: make_fp8(Mo, M, No, torch.float8_e5m2, torch.float8_e4m3fn)))

    # BF16 LM-head chunked CE shapes
    for C in [int(x) for x in args.ce_chunks.split(",") if x.strip()]:
        specs.append((f"bf16_lm_fwd_C{C}", 2.0 * C * 2048 * 32768, lambda C=C: make_bf16_mm(C, 2048, 32768, False, True, False)))
        specs.append((f"bf16_lm_dh_C{C}", 2.0 * C * 32768 * 2048, lambda C=C: make_bf16_mm(C, 32768, 2048, False, False, False)))
        specs.append((f"bf16_lm_dw_mm_C{C}", 2.0 * 32768 * C * 2048, lambda C=C: make_bf16_mm(32768, C, 2048, True, False, False)))
        specs.append((f"bf16_lm_dw_addmm_C{C}", 2.0 * 32768 * C * 2048, lambda C=C: make_bf16_mm(32768, C, 2048, True, False, True)))

    # BF16 Muon NS 2D mm shapes (single / --no-batched-ns)
    for tag, m, k, n, tb in [
        ("ns_2048x5632_syrk", 2048, 5632, 2048, True),
        ("ns_2048x2048_syrk", 2048, 2048, 2048, True),
        ("ns_2048x2048_mm", 2048, 2048, 2048, False),
        ("ns_2048x5632_bx", 2048, 2048, 5632, False),
        ("ns_512x2048_syrk", 512, 2048, 512, True),
        ("ns_512x512_syrk", 512, 512, 512, True),
        ("ns_512x2048_bx", 512, 512, 2048, False),
    ]:
        specs.append((tag, 2.0 * m * k * n, lambda m=m, k=k, n=n, tb=tb: make_bf16_mm(m, k, n, False, tb, False)))

    # BF16 Muon NS 3D bmm shapes (batched_ns bucket sizes for 1B: 128 MiB cap -> N=2/3 for 2048x5632, N=8 for 2048x2048, N=20/32 for 512x2048)
    for tag, bsz, m, k, n, tb in [
        ("bmm_ns_3x2048x5632_syrk", 3, 2048, 5632, 2048, True),
        ("bmm_ns_3x2048x2048_syrk", 3, 2048, 2048, 2048, True),
        ("bmm_ns_3x2048x5632_bx", 3, 2048, 2048, 5632, False),
        ("bmm_ns_8x2048x2048_syrk", 8, 2048, 2048, 2048, True),
        ("bmm_ns_8x2048x2048_bx", 8, 2048, 2048, 2048, False),
        ("bmm_ns_32x512x2048_syrk", 32, 512, 2048, 512, True),
        ("bmm_ns_32x512x512_syrk", 32, 512, 512, 512, True),
        ("bmm_ns_32x512x2048_bx", 32, 512, 512, 2048, False),
    ]:
        specs.append((tag, 2.0 * bsz * m * k * n, lambda bsz=bsz, m=m, k=k, n=n, tb=tb: make_bf16_bmm(bsz, m, k, n, tb)))

    report: list[dict[str, Any]] = []
    t_all = time.perf_counter()
    for idx, (name, flops, factory) in enumerate(specs, 1):
        fn, keep = factory()
        # Untuned baseline (disable tunable) + numerical reference
        tunable.enable(False)
        ref_out = fn().float().clone()
        ms_untuned = _bench_ms(fn, warmup=3, iters=10)
        tf_untuned = flops / (ms_untuned * 1e-3) / 1e12

        # Tune
        tunable.enable(True)
        tunable.tuning_enable(True)
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        tune_s = time.perf_counter() - t0

        # Measure tuned + verify numerical parity against untuned reference
        tunable.tuning_enable(False)
        tun_out = fn().float()
        has_nonfinite = bool(not torch.isfinite(tun_out).all())
        rel_err = float(((tun_out - ref_out).abs().max() / (ref_out.abs().max() + 1e-6)).item())
        ms_tuned = _bench_ms(fn, warmup=3, iters=10)
        tf_tuned = flops / (ms_tuned * 1e-3) / 1e12
        gain = (tf_tuned / tf_untuned - 1.0) * 100.0
        row = {
            "name": name,
            "untuned_ms": round(ms_untuned, 4),
            "untuned_tf": round(tf_untuned, 2),
            "tuned_ms": round(ms_tuned, 4),
            "tuned_tf": round(tf_tuned, 2),
            "gain_pct": round(gain, 2),
            "tune_s": round(tune_s, 2),
            "rel_err": round(rel_err, 6),
            "nonfinite": has_nonfinite,
        }
        report.append(row)
        flag = " [NUMERICAL_MISMATCH!]" if (has_nonfinite or rel_err > 0.05) else ""
        print(
            f"[{idx:02d}/{len(specs)}] {name:28s}: {tf_untuned:6.2f} -> {tf_tuned:6.2f} TF ({gain:+6.1f}%) rel={rel_err:.4e} [{tune_s:.1f}s]{flag}",
            flush=True,
        )
        del keep, fn, ref_out, tun_out
        torch.cuda.empty_cache()

    if hasattr(tunable, "write_file"):
        tunable.write_file(str(out_csv))
    # PyTorch TunableOp also flushes to out_csv on process exit via set_filename(..., insert_device_ordinal=False).
    n_entries = len(tunable.get_results())
    summary = {
        "out_csv": str(out_csv),
        "n_entries": n_entries,
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "ops": report,
    }
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[tune] DONE: wrote {n_entries} entries to {out_csv} in {summary['total_wall_s']}s", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--seed-csv", default="")
    ap.add_argument("--report-json", default="")
    ap.add_argument("--m-list", default="4096,8192")
    ap.add_argument("--ce-chunks", default="512,1024")
    ap.add_argument("--max-tuning-ms", type=int, default=15)
    ap.add_argument("--max-tuning-iters", type=int, default=20)
    ap.add_argument("--allow-mixed-fp8", action="store_true", help="Include mixed e5m2 x e4m3fn ScaledGemm ops (broken in PyTorch 2.14.0+rocm10.1.0)")
    args = ap.parse_args()

    if args.inner:
        return _run_inner(args)

    env = _rocm_env(REPO_ROOT, "")
    cmd = _wrap_egpu_cmd([sys.executable, "-u", str(Path(__file__).resolve()), "--inner", *sys.argv[1:]])
    with gpu_lock(owner="amd-train-opt:tune_gemms"):
        pre = check_egpu_guard()
        if not pre["ok"]:
            raise RuntimeError(f"eGPU guard pre-check failed: {pre}")
        _wait_for_d3hot_quiet(pre.get("raw", ""))
        proc = _run_with_egpu_retry(cmd, cwd=str(REPO_ROOT), env=env)
        post = check_egpu_guard()
        if not post["ok"]:
            raise RuntimeError(f"eGPU guard post-check failed: {post}")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
