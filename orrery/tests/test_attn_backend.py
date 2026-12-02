"""Runtime SDPA backend selection (``set_attention_backend``): numerics, no config change, CPU safety."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from orrery.modeling_orrery import (  # noqa: E402
    GroupedQueryAttention,
    OrreryForCausalLM,
    RotaryEmbedding,
    set_attention_backend,
)
from orrery.tests.test_model_correctness import make_cfg  # noqa: E402

CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="CUDA required")


def _gqa_inputs(dev, dtype, seq=128):
    cfg = make_cfg(num_attention_heads=8, num_key_value_heads=2, hidden_size=256, head_dim=32)
    torch.manual_seed(3)
    gqa = GroupedQueryAttention(cfg).to(dev, dtype)
    rope = RotaryEmbedding(cfg.head_dim, max_position_embeddings=seq)
    x = torch.randn(2, seq, cfg.hidden_size, device=dev, dtype=dtype)
    cos, sin = rope(None, dtype=dtype, past_len=0, seq_len=seq, device=dev)
    return gqa, x, cos, sin


def _run(gqa, x, cos, sin, backend, mask):
    set_attention_backend(gqa, backend)
    xi = x.clone().requires_grad_(True)
    out = gqa(xi, cos, sin, attention_mask=mask)
    out.float().square().sum().backward()
    grads = {n: p.grad.clone() for n, p in gqa.named_parameters()}
    for p in gqa.parameters():
        p.grad = None
    return out.detach(), xi.grad.clone(), grads


def test_set_attention_backend_validates_and_reaches_every_module():
    model = OrreryForCausalLM(make_cfg())
    n = set_attention_backend(model, "cudnn")
    gqas = [m for m in model.modules() if isinstance(m, GroupedQueryAttention)]
    assert n == len(gqas) and n > 0
    assert all(m.attn_backend == "cudnn" for m in gqas)
    with pytest.raises(ValueError, match="attention backend"):
        set_attention_backend(model, "flash9000")
    set_attention_backend(model, "auto")
    assert all(m.attn_backend == "auto" for m in gqas)


def test_backend_does_not_touch_config_or_state_dict_keys():
    model = OrreryForCausalLM(make_cfg())
    cfg_before = model.config.to_dict()
    keys_before = list(model.state_dict().keys())
    for name in ("cudnn", "efficient", "math", "auto"):
        set_attention_backend(model, name)
    assert model.config.to_dict() == cfg_before
    assert list(model.state_dict().keys()) == keys_before
    assert "attn_backend" not in str(cfg_before)


@pytest.mark.parametrize("backend", ["cudnn", "efficient", "math", "auto"])
def test_cpu_backend_set_does_not_crash_and_matches(backend):
    gqa, x, cos, sin = _gqa_inputs(torch.device("cpu"), torch.float32, seq=16)
    mask = torch.ones(2, 16, dtype=torch.long)
    mask[0, :3] = 0
    for m in (None, mask):
        ref = _run(gqa, x, cos, sin, "auto", m)
        got = _run(gqa, x, cos, sin, backend, m)
        torch.testing.assert_close(got[0], ref[0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(got[1], ref[1], atol=1e-5, rtol=1e-5)


@needs_cuda
@pytest.mark.parametrize("backend", ["cudnn", "efficient", "math"])
@pytest.mark.parametrize("use_mask", [False, True])
def test_cuda_bf16_outputs_and_grads_match_auto(backend, use_mask):
    dev = torch.device("cuda")
    gqa, x, cos, sin = _gqa_inputs(dev, torch.bfloat16)
    mask = None
    if use_mask:
        mask = torch.ones(2, 128, dtype=torch.long, device=dev)
        mask[0, :5] = 0
    ref_out, ref_xg, ref_g = _run(gqa, x, cos, sin, "auto", mask)
    out, xg, g = _run(gqa, x, cos, sin, backend, mask)
    torch.testing.assert_close(out, ref_out, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(xg, ref_xg, atol=5e-2, rtol=5e-2)
    for name in ref_g:
        scale = ref_g[name].float().abs().max().clamp_min(1e-6)
        err = (g[name].float() - ref_g[name].float()).abs().max() / scale
        assert err < 5e-2, (name, float(err))


@needs_cuda
def test_cuda_fp32_survives_cudnn():
    """cuDNN attention does not take fp32; the priority list must fall through to another kernel, not raise."""
    dev = torch.device("cuda")
    gqa, x, cos, sin = _gqa_inputs(dev, torch.float32, seq=32)
    ref = _run(gqa, x, cos, sin, "auto", None)
    got = _run(gqa, x, cos, sin, "cudnn", None)
    torch.testing.assert_close(got[0], ref[0], atol=2e-3, rtol=2e-3)
