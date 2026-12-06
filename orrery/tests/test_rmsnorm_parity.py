"""C12: RMSNorm via F.rms_norm keeps the eager formula's rounding points (fwd + grads, fp32 and bf16)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import orrery.modeling_orrery as modeling  # noqa: E402
from orrery.modeling_orrery import RMSNorm  # noqa: E402


def _old(x, weight, eps):
    orig = x.dtype
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(orig) * weight


def _ulp_diff(a, b, dtype):
    """Max difference in units of the dtype's spacing at the value's magnitude (2**floor(log2|x|) * eps)."""
    eps = torch.finfo(dtype).eps
    a, b = a.detach().float(), b.detach().float()
    mag = torch.maximum(a.abs(), b.abs()).clamp_min(1e-30)
    spacing = torch.exp2(torch.floor(torch.log2(mag))) * eps
    return float(((a - b).abs() / spacing).max())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_forward_and_grads_match_old_formula(dtype):
    assert modeling._HAS_F_RMS_NORM
    torch.manual_seed(0)
    norm = RMSNorm(96, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(96).abs() + 0.5)
    base = (torch.randn(4, 17, 96) * 3).to(dtype)
    x1 = base.clone().requires_grad_(True)
    x2 = base.clone().requires_grad_(True)
    w2 = norm.weight.detach().clone().requires_grad_(True)
    y_new = norm(x1)
    y_old = _old(x2, w2, norm.eps)
    assert y_new.dtype == y_old.dtype  # fp32 weight promotes a bf16 input's output, as before
    g = torch.randn_like(y_new)
    y_new.backward(g)
    y_old.backward(g)
    ulp = 1.0 if dtype == torch.bfloat16 else 8.0  # fp32: kernel reassociation only
    assert _ulp_diff(y_new, y_old, dtype) <= ulp
    assert torch.allclose(x1.grad.float(), x2.grad.float(), rtol=2e-2 if dtype == torch.bfloat16 else 1e-4, atol=1e-5)
    assert torch.allclose(norm.weight.grad, w2.grad, rtol=2e-2 if dtype == torch.bfloat16 else 1e-4, atol=1e-5)


def test_fused_rms_norm_is_called(monkeypatch):
    calls = []
    real = torch.nn.functional.rms_norm

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(modeling.F, "rms_norm", spy)
    RMSNorm(32)(torch.randn(2, 32))
    assert calls, "RMSNorm did not take the fused F.rms_norm path"


def test_fallback_when_rms_norm_unavailable(monkeypatch):
    monkeypatch.setattr(modeling, "_HAS_F_RMS_NORM", False)
    norm = RMSNorm(32)
    x = torch.randn(3, 5, 32, dtype=torch.bfloat16)
    assert torch.equal(norm(x), _old(x, norm.weight, norm.eps))


def test_zero_input_is_finite():
    norm = RMSNorm(16)
    assert torch.isfinite(norm(torch.zeros(2, 16))).all()
