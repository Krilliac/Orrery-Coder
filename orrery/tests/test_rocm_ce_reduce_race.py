"""ROCm backend regression for the online-CE kernel's shared-memory race (gfx1200, 2026-12-18).

``online_ce_fwd_bwd_*`` reduces the row maximum and then the row sum through the same ``__shared__`` array. The
reduction helpers used to return ``smem[0]`` with no barrier after the read, so a fast wave could start the second
reduction and overwrite ``smem[0]`` before a slow wave had read the maximum. Those waves then normalised by the wrong
value: the row's CE came out too large by ~15 nats, or ``inf`` once the row's top logit exceeded ~89 (``expf``
overflow), and the gradient rows were garbage. Measured on an RX 9060 XT next to a training job: 3,521 wrong rows
(503 inf) in 3.07M before the fix, 0 in 9.2M after. Skips where the ROCm fused kernels are unavailable.
"""
from __future__ import annotations

import ctypes

import pytest
import torch

import orrery.fused_rocm_ops as fo

pytestmark = pytest.mark.backend


@pytest.mark.parametrize("peak,need_grad", [(95.0, 1), (95.0, 0), (20.0, 1)])
def test_online_ce_rows_match_fp32_reference(peak: float, need_grad: int):
    if not fo.rocm_fused_ops_available():
        pytest.skip("ROCm fused HIP kernels are not available on this host")
    dev = torch.device("cuda")
    rows, vocab, iters = 512, 32768, 2000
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
    for _ in range(iters):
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
        bad = bad + (((ce_row - ref).abs() > 0.05) | ~torch.isfinite(ce_row)).sum()
    assert int(bad) == 0, f"{int(bad)} of {rows * iters} CE rows differ from the fp32 reference"
