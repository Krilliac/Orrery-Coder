"""ROCm backend regression for the online-CE kernel's shared-memory race (gfx1200, 2026-12-18).

``online_ce_fwd_bwd_*`` reduces the row maximum and then the row sum through the same ``__shared__`` array. The
reduction helpers used to return ``smem[0]`` with no barrier after the read, so a fast wave could start the second
reduction and overwrite ``smem[0]`` before a slow wave had read the maximum. Those waves then normalised by the wrong
value: the row's CE came out too large by ~15 nats, or ``inf`` once the row's top logit exceeded ~89 (``expf``
overflow), and the gradient rows were garbage.

The race is a timing fault, so the test launches the kernel many times. Every measurement so far was taken on an
RX 9060 XT that a training job was using at the same time (wrong rows in roughly 1 of 600 before the fix, none
after); how often it shows on an otherwise idle GPU is not measured. Skips where the ROCm fused kernels are
unavailable. Also runs as a script (no pytest needed on the GPU host):

    python orrery/tests/test_rocm_ce_reduce_race.py [iters]
"""
from __future__ import annotations

import ctypes
import sys

import torch

CASES = ((95.0, 1), (95.0, 0), (20.0, 1))
DEFAULT_ITERS = 4000


def count_bad_ce_rows(peak: float, need_grad: int, iters: int = DEFAULT_ITERS) -> dict[str, int]:
    """Launch the bf16 CE kernel ``iters`` times on 512 confident rows; count rows off the fp32 reference (~64 MiB)."""
    import orrery.fused_rocm_ops as fo

    dev = torch.device("cuda")
    rows, vocab = 512, 32768
    gen = torch.Generator(device="cpu").manual_seed(0)
    base = torch.randn(rows, vocab, generator=gen) * 3.0
    y = torch.randint(0, vocab, (rows,), generator=gen)
    base[torch.arange(rows), y] = peak  # a confident row: the top logit sits in one wave only
    master = base.to(dev, torch.bfloat16)
    yc = y.to(dev)
    ref = torch.nn.functional.cross_entropy(master.float(), yc, reduction="none")
    work = torch.empty_like(master)
    ce_row = torch.empty(rows, device=dev, dtype=torch.float32)
    z_row = torch.empty_like(ce_row)
    bad = torch.zeros((), device=dev)
    inf = torch.zeros((), device=dev)
    for it in range(iters):
        work.copy_(master)
        fo._launch_kernel(
            dev,
            "online_ce_fwd_bwd_bf16",
            (rows, 1, 1),
            (256, 1, 1),
            [
                ctypes.c_void_p(work.data_ptr()), ctypes.c_void_p(yc.data_ptr()), ctypes.c_void_p(work.data_ptr()),
                ctypes.c_void_p(ce_row.data_ptr()), ctypes.c_void_p(z_row.data_ptr()),
                ctypes.c_int32(rows), ctypes.c_int32(vocab),
                ctypes.c_float(0.0), ctypes.c_float(1.0), ctypes.c_float(0.0), ctypes.c_int32(need_grad),
            ],
        )
        nonfinite = ~torch.isfinite(ce_row)
        bad = bad + (((ce_row - ref).abs() > 0.05) | nonfinite).sum()
        inf = inf + nonfinite.sum()
        if it % 64 == 63:
            torch.cuda.synchronize()
    return {"rows": rows * iters, "bad_rows": int(bad), "inf_rows": int(inf)}


def _main(argv: list[str]) -> int:
    iters = int(argv[1]) if len(argv) > 1 else DEFAULT_ITERS
    total = 0
    for peak, need_grad in CASES:
        res = count_bad_ce_rows(peak, need_grad, iters)
        total += res["bad_rows"]
        print(f"peak={peak:g} need_grad={need_grad} {res}", flush=True)
    print(("FAILED" if total else "PASSED") + f": {total} wrong CE rows", flush=True)
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv))

import pytest  # noqa: E402 - after the script entry point, so the file runs on a host without pytest

pytestmark = pytest.mark.backend


@pytest.mark.parametrize("peak,need_grad", CASES)
def test_online_ce_rows_match_fp32_reference(peak: float, need_grad: int):
    import orrery.fused_rocm_ops as fo

    if not fo.rocm_fused_ops_available():
        pytest.skip("ROCm fused HIP kernels are not available on this host")
    res = count_bad_ce_rows(peak, need_grad)
    assert res["bad_rows"] == 0, f"{res['bad_rows']} of {res['rows']} CE rows differ from the fp32 reference ({res['inf_rows']} inf)"
