"""Pre-tune ROCm TunableOp (hipBLASLt / rocBLAS) GEMM & Small-M shapes for Orrery-Coder 1B
(`zero-core-1b-gqa`) inference prefill (`M in 128, 1024, 1984`) and batched decode (`M in 1, 4, 8, 16`)
on AMD Radeon RX 9060 XT (`gfx1200`).

Saves a clean TunableOp CSV (loaded explicitly via `torch.cuda.tunable.read_file()`, avoiding the
`PYTORCH_TUNABLEOP_FILENAME` ordinal-0 suffix trap).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time
import torch
import torch.nn.functional as F

SHAPES_1B = [
    ("qkv", 2048, 3072),
    ("o_proj", 2048, 2048),
    ("gate_up", 2048, 11264),
    ("down", 5632, 2048),
    ("lm_head", 2048, 32768),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed-csv", type=Path, default=None)
    p.add_argument("--out-csv", type=Path, required=True)
    p.add_argument("--bf16-m", type=int, nargs="+", default=[1, 8, 16, 1024, 1984])
    p.add_argument("--fp8-m", type=int, nargs="+", default=[1, 4, 8, 16, 128, 1024, 1984])
    p.add_argument("--max-tuning-ms", type=int, default=5)
    p.add_argument("--max-tuning-iters", type=int, default=5)
    p.add_argument("--algo-count", type=int, default=48, help="Limit hipBLASLt requested heuristic algos per shape for fast tuning")
    p.add_argument("--time-budget-s", type=float, default=80.0)
    return p.parse_args()


def _dump_tunable_csv(out_csv: Path) -> int:
    vals = torch.cuda.tunable.get_validators()
    res = torch.cuda.tunable.get_results()
    lines = [f"Validator,{k},{v}" for k, v in vals]
    lines += [f"{op},{params},{inst},{dur}" for op, params, inst, dur in res]
    out_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(res)


@torch.inference_mode()
def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is None:
        raise RuntimeError("ROCm GPU required")
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(0)
    print(f"[tune] device={props.name} arch={getattr(props, 'gcnArchName', '')}", flush=True)

    out_csv = args.out_csv.expanduser().resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    torch.cuda.tunable.enable(True)
    torch.cuda.tunable.set_filename(str(out_csv), insert_device_ordinal=False)
    if args.seed_csv is not None and args.seed_csv.expanduser().is_file():
        torch.cuda.tunable.read_file(str(args.seed_csv.expanduser().resolve()))
        print(f"[tune] seeded {len(torch.cuda.tunable.get_results())} entries from {args.seed_csv}", flush=True)

    if hasattr(torch.cuda.tunable, "set_cublaslt_requested_algo_count") and args.algo_count > 0:
        torch.cuda.tunable.set_cublaslt_requested_algo_count(int(args.algo_count))
    torch.cuda.tunable.set_max_tuning_duration(int(args.max_tuning_ms))
    torch.cuda.tunable.set_max_tuning_iterations(int(args.max_tuning_iters))
    torch.cuda.tunable.tuning_enable(True)

    t0 = time.perf_counter()

    # Priority order: FP8 prefill (L1024, L1984, L128) & batched decode (16, 8, 4, 1), then BF16 prefill & decode
    scale = torch.tensor(0.01, dtype=torch.float32, device=dev)
    fp8_order = [1024, 1984, 128, 16, 8, 4, 1]
    fp8_ms = [m for m in fp8_order if m in args.fp8_m] + [m for m in args.fp8_m if m not in fp8_order]
    for M in fp8_ms:
        if time.perf_counter() - t0 >= args.time_budget_s:
            break
        for name, K, N in SHAPES_1B:
            if name == "lm_head" and M not in (1, 4, 8, 16, 1024):
                continue
            if time.perf_counter() - t0 >= args.time_budget_s:
                break
            wq = torch.randn(N, K, device=dev, dtype=torch.bfloat16).clamp(-448, 448).to(torch.float8_e4m3fn).contiguous()
            xq = torch.randn(M, K, device=dev, dtype=torch.bfloat16).clamp(-448, 448).to(torch.float8_e4m3fn).contiguous()
            _ = torch._scaled_mm(xq, wq.t(), scale_a=scale, scale_b=scale, out_dtype=torch.bfloat16, use_fast_accum=False)
            torch.cuda.synchronize()
            del wq, xq
        n_cur = _dump_tunable_csv(out_csv)
        print(f"[tune] FP8t M={M} done ({n_cur} ops, {time.perf_counter() - t0:.1f}s)", flush=True)

    bf16_order = [1024, 1984, 1, 16, 8, 4, 128]
    bf16_ms = [m for m in bf16_order if m in args.bf16_m] + [m for m in args.bf16_m if m not in bf16_order]
    for M in bf16_ms:
        if time.perf_counter() - t0 >= args.time_budget_s:
            break
        for name, K, N in SHAPES_1B:
            if name == "lm_head" and M not in (1, 4, 8, 16, 1024):
                continue
            if time.perf_counter() - t0 >= args.time_budget_s:
                break
            w = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.05
            x = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.1
            _ = F.linear(x, w)
            torch.cuda.synchronize()
            del w, x
        n_cur = _dump_tunable_csv(out_csv)
        print(f"[tune] BF16 M={M} done ({n_cur} ops, {time.perf_counter() - t0:.1f}s)", flush=True)

    torch.cuda.tunable.tuning_enable(False)
    n_res = _dump_tunable_csv(out_csv)
    print(f"[tune] wrote {n_res} TunableOp entries to {out_csv} in {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
