"""Child process for test_trainpath_precision.py: runs the SR-BF16 Muon weight-update Triton kernel under
TRITON_INTERPRET=1 on CPU tensors and prints one JSON line of measurements. The parent sets TRITON_INTERPRET and
CUDA_VISIBLE_DEVICES=-1 before this process starts (the interpreter decision is taken when the kernel is decorated, at
import of orrery.muon), so this must never be imported into the pytest process."""
from __future__ import annotations

import json
import os
import sys

assert os.environ.get("TRITON_INTERPRET") == "1", "TRITON_INTERPRET=1 must be set by the parent"
sys.path.insert(0, sys.argv[1])

import torch  # noqa: E402
import triton.language as tl  # noqa: E402

import orrery.muon as M  # noqa: E402

assert not torch.cuda.is_available()
K = M._triton_sr_muon_update_kernel


def run(p: torch.Tensor, u: torch.Tensor, lr: float, scale: float, wd: float, seed: int) -> torch.Tensor:
    p = p.clone()
    n = p.numel()
    decay_mul = 1.0 - lr * wd if wd != 0.0 else 1.0
    K[((n + 1023) // 1024,)](
        p, u.contiguous(), n, float(decay_mul), float(-lr * scale), int(seed & 0x7FFFFFFF),
        CAUTIOUS_WD=tl.constexpr(False), LR_WD=float(lr * wd), BLOCK_SIZE=tl.constexpr(1024),
    )
    return p


def main() -> None:
    torch.manual_seed(0)
    n, reps = 4096, 400
    p0 = (torch.randn(n) * 0.05).to(torch.bfloat16)
    u = torch.randn(n).to(torch.bfloat16)
    lr, scale, wd = 1e-4, 0.2 * (2048 ** 0.5), 0.05
    target = (p0.float() * (1 - lr * wd) + u.float() * (-lr * scale)).double()
    ulp = torch.pow(2.0, torch.floor(torch.log2(target.abs().clamp_min(1e-30))) - 7)

    # The optimizer's own seed stream (fp32 optimizer state + SR weights: the live configuration).
    model = torch.nn.Sequential(torch.nn.Linear(8, 8, bias=False))
    opt = M.HybridMuonAdamW.from_model(model, sr_weights=True)
    assert opt.state_dtype == torch.float32 and opt.sr_weights
    seeds = [opt._next_sr_triton_seed(torch.device("cpu")) for _ in range(reps)]

    acc = torch.zeros(n, dtype=torch.float64)
    first = None
    outs_head = []
    for s in seeds:
        o = run(p0, u, lr, scale, wd, s)
        if first is None:
            first = o
        if len(outs_head) < 16:
            outs_head.append(o[:64].float().sum().item())
        acc += o.double()
    err = (acc / reps - target) / ulp

    # Reference path used for the optimizer moments: store_state_ (torch SR).
    g = torch.Generator().manual_seed(1)
    acc2 = torch.zeros(n, dtype=torch.float64)
    for _ in range(reps):
        pp = p0.clone()
        p32 = pp.float().mul_(1 - lr * wd).add_(u.float(), alpha=-lr * scale)
        M.store_state_(pp, p32, g)
        acc2 += pp.double()
    err_ref = (acc2 / reps - target) / ulp

    pinf = torch.tensor([float("inf"), float("-inf"), float("nan"), 1.0] * 256, dtype=torch.bfloat16)
    o_inf = run(pinf, torch.zeros(1024, dtype=torch.bfloat16), lr, scale, 0.0, 7)
    noop = run(p0, torch.zeros(n, dtype=torch.bfloat16), lr, scale, 0.0, 12345)

    print(json.dumps({
        "unique_seeds": len(set(seeds)),
        "reps": reps,
        "mean_bias_ulp": err.mean().item(),
        "ref_mean_bias_ulp": err_ref.mean().item(),
        "output_dtype_bf16": first.dtype == torch.bfloat16,
        "changed_from_input": bool((first != p0).any()),  # the update is not a no-op
        "outputs_vary_across_seeds": bool(len({float(o) for o in outs_head}) > 1),
        "within_1_ulp": bool(((first.double() - target).abs() <= ulp * 1.0001).all()),
        "inf_nan_passthrough": [bool(torch.isinf(o_inf[0]).item() and o_inf[0] > 0),
                                bool(torch.isinf(o_inf[1]).item() and o_inf[1] < 0),
                                bool(torch.isnan(o_inf[2]).item()), bool(o_inf[3] == 1.0)],
        "noop_preserves": bool(torch.equal(noop, p0)),
    }))


if __name__ == "__main__":
    main()
