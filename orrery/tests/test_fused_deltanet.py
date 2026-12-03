"""Tests for Orrery-Zero fused chunkwise-WY GatedDeltaNet kernels and modeling integration."""
from __future__ import annotations

import gc
import inspect
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import orrery.fused_deltanet as fused_mod  # noqa: E402
import orrery.modeling_orrery as modeling  # noqa: E402
from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.fused_deltanet import (  # noqa: E402
    fused_chunkwise_gated_deltanet,
    fused_deltanet_available,
    fused_deltanet_backend,
)
from orrery.modeling_orrery import (  # noqa: E402
    GatedDeltaNetAttention,
    OrreryCache,
    OrreryForCausalLM,
    set_deltanet_backend,
)
from orrery.v3_core import build_v3_hybrid_layer_types  # noqa: E402

CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="CUDA required")


@pytest.fixture(autouse=True)
def _disable_tf32_for_strict_fp32_parity():
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


def _make_hybrid_cfg(**overrides) -> OrreryConfig:
    base = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_prelude_layers=0,
        num_trunk_layers=4,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        deltanet_heads=4,
        deltanet_head_dim=16,
        deltanet_chunk_size=16,
        deltanet_decay_mode="mamba2",
        trunk_layer_types=build_v3_hybrid_layer_types(4, ratio=3),
        use_engram=False,
        num_experts=1,
        logit_softcap=30.0,
        use_chunked_ce=False,
        max_position_embeddings=512,
        tie_word_embeddings=True,
    )
    base.update(overrides)
    return OrreryConfig(**base)


def _reference_layer_for(dim: int, chunk_size: int, device: torch.device) -> GatedDeltaNetAttention:
    cfg = _make_hybrid_cfg(
        hidden_size=dim * 2,
        intermediate_size=dim * 4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=dim,
        deltanet_heads=2,
        deltanet_head_dim=dim,
        deltanet_chunk_size=chunk_size,
        num_trunk_layers=1,
        trunk_layer_types=["deltanet"],
    )
    return GatedDeltaNetAttention(cfg).to(device).eval()


def _make_gdn_inputs(
    B: int,
    H: int,
    T: int,
    D: int,
    device: torch.device,
    *,
    correlated: bool = False,
    with_initial_state: bool = True,
    seed: int = 123,
):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = F.normalize(torch.randn(B, H, T, D, generator=g), p=2, dim=-1).to(device)
    if correlated:
        base_k = F.normalize(torch.randn(B, H, 1, D, generator=g), p=2, dim=-1)
        k = F.normalize(base_k + 0.08 * torch.randn(B, H, T, D, generator=g), p=2, dim=-1).to(device)
        beta = (torch.rand(B, H, T, generator=g) * 1.9).to(device=device, dtype=torch.float32)
    else:
        k = F.normalize(torch.randn(B, H, T, D, generator=g), p=2, dim=-1).to(device)
        beta = torch.sigmoid(torch.randn(B, H, T, generator=g)).to(device=device, dtype=torch.float32)
    v = torch.randn(B, H, T, D, generator=g).to(device)
    log_alpha = (-F.softplus(torch.randn(B, H, T, generator=g))).to(device=device, dtype=torch.float32)
    s0 = (torch.randn(B, H, D, D, generator=g) * 0.1).to(device=device, dtype=torch.float32) if with_initial_state else None
    return q, k, v, log_alpha, beta, s0


def _clone_grad_inputs(q, k, v, log_alpha, beta, s0):
    return (
        q.detach().clone().requires_grad_(True),
        k.detach().clone().requires_grad_(True),
        v.detach().clone().requires_grad_(True),
        log_alpha.detach().clone().requires_grad_(True),
        beta.detach().clone().requires_grad_(True),
        s0.detach().clone().requires_grad_(True) if s0 is not None else None,
    )


def _devices_to_test() -> list[torch.device]:
    devs = [torch.device("cpu")]
    if CUDA:
        devs.append(torch.device("cuda"))
    return devs


@pytest.mark.parametrize("device", _devices_to_test(), ids=lambda d: d.type)
@pytest.mark.parametrize("chunk_size", [16, 32, 64])
@pytest.mark.parametrize("head_dim", [16, 32, 64])
@pytest.mark.parametrize("seq_len", [77, 150])
@pytest.mark.parametrize("correlated", [False, True])
def test_fused_kernel_parity_and_all_6_grads(
    device: torch.device,
    chunk_size: int,
    head_dim: int,
    seq_len: int,
    correlated: bool,
):
    """Forward out, final_state, and ALL 6 gradients must match _step_recurrent & _chunkwise_parallel in FP32."""
    if device.type == "cuda":
        expected_backend = "hip" if getattr(torch.version, "hip", None) is not None else "triton"
        assert fused_deltanet_backend(device) == expected_backend
        assert fused_deltanet_available(device)
    else:
        assert fused_deltanet_backend(device) == "torch_fallback"

    B, H = 2, 3
    seed_base = chunk_size * 100 + head_dim + seq_len + (10000 if correlated else 0)
    torch.manual_seed(seed_base)
    q, k, v, la, beta, s0 = _make_gdn_inputs(
        B, H, seq_len, head_dim, device, correlated=correlated, with_initial_state=True, seed=seed_base
    )
    g_out = torch.randn_like(q)
    g_sf = torch.randn_like(s0)

    ref_layer = _reference_layer_for(head_dim, chunk_size, device)

    # 1. Exact FP32 step recurrence reference
    qr, kr, vr, lar, br, s0r = _clone_grad_inputs(q, k, v, la, beta, s0)
    out_rec, sf_rec = ref_layer._step_recurrent(qr, kr, vr, torch.exp(lar), br, s0r)
    ((out_rec * g_out).sum() + (sf_rec * g_sf).sum()).backward()

    # 2. Eager chunkwise parallel reference
    qc, kc, vc, lac, bc, s0c = _clone_grad_inputs(q, k, v, la, beta, s0)
    out_cp, sf_cp = ref_layer._chunkwise_parallel(qc, kc, vc, lac, bc, s0c)
    ((out_cp * g_out).sum() + (sf_cp * g_sf).sum()).backward()

    # 3. Fused kernel (both output_final_state=True and False)
    qf, kf, vf, laf, bf, s0f = _clone_grad_inputs(q, k, v, la, beta, s0)
    out_f, sf_f = fused_chunkwise_gated_deltanet(
        qf, kf, vf, laf, bf, initial_state=s0f, chunk_size=chunk_size, output_final_state=True
    )
    assert sf_f is not None
    ((out_f * g_out).sum() + (sf_f * g_sf).sum()).backward()

    tol = 5e-5
    for name, got, ref_r, ref_c in [
        ("out", out_f, out_rec, out_cp),
        ("final_state", sf_f, sf_rec, sf_cp),
        ("dq", qf.grad, qr.grad, qc.grad),
        ("dk", kf.grad, kr.grad, kc.grad),
        ("dv", vf.grad, vr.grad, vc.grad),
        ("dlog_alpha", laf.grad, lar.grad, lac.grad),
        ("dbeta", bf.grad, br.grad, bc.grad),
        ("dinitial_state", s0f.grad, s0r.grad, s0c.grad),
    ]:
        assert got is not None and torch.isfinite(got).all(), f"Non-finite/None {name}"
        diff_r = float((got - ref_r).abs().max().item())
        diff_c = float((got - ref_c).abs().max().item())
        assert torch.allclose(got, ref_r, atol=tol, rtol=tol), (
            f"{device.type} C={chunk_size} D={head_dim} T={seq_len} corr={correlated} {name} vs recurrent: {diff_r}"
        )
        assert torch.allclose(got, ref_c, atol=tol, rtol=tol), (
            f"{device.type} C={chunk_size} D={head_dim} T={seq_len} corr={correlated} {name} vs chunkwise: {diff_c}"
        )

    # Verify output_final_state=False returns None and still backprops all 6 grads
    qf2, kf2, vf2, laf2, bf2, s0f2 = _clone_grad_inputs(q, k, v, la, beta, s0)
    out_f2, sf_f2 = fused_chunkwise_gated_deltanet(
        qf2, kf2, vf2, laf2, bf2, initial_state=s0f2, chunk_size=chunk_size, output_final_state=False
    )
    assert sf_f2 is None
    assert torch.allclose(out_f2, out_f.detach(), atol=1e-6, rtol=1e-6)
    (out_f2 * g_out).sum().backward()
    for t in (qf2, kf2, vf2, laf2, bf2, s0f2):
        assert t.grad is not None and torch.isfinite(t.grad).all() and t.grad.abs().sum().item() > 0


@needs_cuda
@pytest.mark.parametrize("chunk_size", [16, 64])
def test_cuda_head_dim_128_and_zero_initial_state_parity(chunk_size: int):
    """Verify D=128 with initial_state=None matches _step_recurrent in FP32 on CUDA."""
    dev = torch.device("cuda")
    torch.manual_seed(77 + chunk_size)
    q, k, v, la, beta, _ = _make_gdn_inputs(2, 2, 77, 128, dev, correlated=True, with_initial_state=False, seed=77)
    g_out = torch.randn_like(q)
    g_sf = torch.randn(2, 2, 128, 128, device=dev, dtype=torch.float32)

    ref_layer = _reference_layer_for(128, chunk_size, dev)
    qr, kr, vr, lar, br, _ = _clone_grad_inputs(q, k, v, la, beta, None)
    out_r, sf_r = ref_layer._step_recurrent(qr, kr, vr, torch.exp(lar), br, None)
    ((out_r * g_out).sum() + (sf_r * g_sf).sum()).backward()

    qf, kf, vf, laf, bf, _ = _clone_grad_inputs(q, k, v, la, beta, None)
    out_f, sf_f = fused_chunkwise_gated_deltanet(
        qf, kf, vf, laf, bf, initial_state=None, chunk_size=chunk_size, output_final_state=True
    )
    ((out_f * g_out).sum() + (sf_f * g_sf).sum()).backward()

    for name, got, ref in [
        ("out", out_f, out_r),
        ("sf", sf_f, sf_r),
        ("dq", qf.grad, qr.grad),
        ("dk", kf.grad, kr.grad),
        ("dv", vf.grad, vr.grad),
        ("dla", laf.grad, lar.grad),
        ("db", bf.grad, br.grad),
    ]:
        diff = float((got - ref).abs().max().item())
        assert torch.allclose(got, ref, atol=5e-5, rtol=5e-5), f"D=128 C={chunk_size} {name} diff={diff}"


def test_input_validation_and_empty_sequences():
    q = torch.zeros(0, 2, 16, 16)
    la = torch.zeros(0, 2, 16)
    out, sf = fused_chunkwise_gated_deltanet(q, q, q, la, la, chunk_size=16, output_final_state=True)
    assert out.shape == (0, 2, 16, 16) and sf.shape == (0, 2, 16, 16)

    q1 = torch.randn(1, 2, 16, 16)
    la1 = -torch.ones(1, 2, 16)
    with pytest.raises(ValueError, match="chunk_size"):
        fused_chunkwise_gated_deltanet(q1, q1, q1, la1, la1, chunk_size=8)
    with pytest.raises(ValueError, match="head_dim"):
        q24 = torch.randn(1, 2, 16, 24)
        fused_chunkwise_gated_deltanet(q24, q24, q24, la1, la1, chunk_size=16)


@needs_cuda
@pytest.mark.parametrize("decay_mode", ["mamba2", "logsigmoid"])
@pytest.mark.parametrize("use_mask", [False, True])
@pytest.mark.parametrize("seq_len", [77, 150])
def test_layer_dispatch_masks_decay_modes_and_grads_cuda(decay_mode: str, use_mask: bool, seq_len: int):
    """GatedDeltaNetAttention on CUDA must match eager _chunkwise_parallel & _step_recurrent across masks & decay modes."""
    torch.manual_seed(9)
    dev = torch.device("cuda")
    cfg = _make_hybrid_cfg(
        hidden_size=128,
        intermediate_size=256,
        deltanet_heads=4,
        deltanet_head_dim=32,
        deltanet_chunk_size=32,
        deltanet_decay_mode=decay_mode,
        num_trunk_layers=1,
        trunk_layer_types=["deltanet"],
    )
    layer = GatedDeltaNetAttention(cfg).to(dev)
    x = torch.randn(2, seq_len, cfg.hidden_size, device=dev)
    mask = None
    if use_mask:
        mask = torch.ones(2, seq_len, device=dev, dtype=torch.long)
        mask[0, :11] = 0
        mask[1, -13:] = 0

    def _run(backend_name: str, force_rec: bool = False):
        layer.zero_grad(set_to_none=True)
        layer.deltanet_backend = backend_name
        xi = x.clone().requires_grad_(True)
        cache = OrreryCache()
        y = layer(xi, cache=cache, slot_idx=0, use_cache=True, force_recurrent=force_rec, attention_mask=mask)
        y.square().sum().backward()
        grads = {n: p.grad.clone() for n, p in layer.named_parameters() if p.grad is not None}
        return y.detach(), cache.delta_state[0].clone(), xi.grad.clone(), grads

    y_f, s_f, xg_f, g_f = _run("orrery_fused", False)
    y_e, s_e, xg_e, g_e = _run("eager", False)
    y_r, s_r, xg_r, g_r = _run("eager", True)

    assert torch.allclose(y_f, y_e, atol=5e-4, rtol=5e-4)
    assert torch.allclose(y_f, y_r, atol=5e-4, rtol=5e-4)
    assert torch.allclose(s_f, s_e, atol=5e-4, rtol=5e-4)
    assert torch.allclose(s_f, s_r, atol=5e-4, rtol=5e-4)
    assert torch.allclose(xg_f, xg_r, atol=5e-4, rtol=5e-4)
    for k_name in g_r:
        diff = float((g_f[k_name] - g_r[k_name]).abs().max().item())
        assert diff < 1e-3, f"{decay_mode} mask={use_mask} {k_name} grad diff={diff}"


@needs_cuda
def test_backend_selection_and_single_token_decode_routing(monkeypatch):
    """Verify auto -> fla (or orrery_fused if fla absent), explicit orrery_fused, seq=1 -> _FLA_RECURRENT_GDN, eager -> native."""
    cfg = _make_hybrid_cfg(deltanet_chunk_size=16, deltanet_head_dim=16)
    model = OrreryForCausalLM(cfg).cuda().eval()

    with pytest.raises(ValueError, match="deltanet backend"):
        set_deltanet_backend(model, "invalid_backend")

    cfg_before = model.config.to_dict()
    keys_before = list(model.state_dict().keys())
    n_set = set_deltanet_backend(model, "orrery_fused")
    assert n_set == 3  # 3:1 hybrid of 4 layers has 3 deltanet layers
    assert model.config.to_dict() == cfg_before
    assert list(model.state_dict().keys()) == keys_before

    layer = model.model.trunk[0].mixer
    assert isinstance(layer, GatedDeltaNetAttention)

    fused_calls = []
    real_fused = fused_mod.fused_chunkwise_gated_deltanet

    def _spy_fused(*args, **kwargs):
        fused_calls.append(tuple(args[0].shape))
        return real_fused(*args, **kwargs)

    monkeypatch.setattr(fused_mod, "fused_chunkwise_gated_deltanet", _spy_fused)

    fla_chunk_calls = []
    if modeling._FLA_CHUNK_GDN is not None:
        real_fla_chunk = modeling._FLA_CHUNK_GDN

        def _spy_fla_chunk(*args, **kwargs):
            fla_chunk_calls.append(tuple(args[0].shape))
            return real_fla_chunk(*args, **kwargs)

        monkeypatch.setattr(modeling, "_FLA_CHUNK_GDN", _spy_fla_chunk)

    rec_calls = []
    if modeling._FLA_RECURRENT_GDN is not None:
        real_rec = modeling._FLA_RECURRENT_GDN

        def _spy_rec(*args, **kwargs):
            rec_calls.append(tuple(args[0].shape))
            return real_rec(*args, **kwargs)

        monkeypatch.setattr(modeling, "_FLA_RECURRENT_GDN", _spy_rec)

    set_deltanet_backend(model, "auto")
    x_pre = torch.randn(2, 25, cfg.hidden_size, device="cuda")
    x_tok = torch.randn(2, 1, cfg.hidden_size, device="cuda")
    cache = OrreryCache()
    # FP32 auto preserves exact IEEE FP32 precision via orrery_fused (avoids fla TF32 drift)
    with torch.no_grad():
        _ = layer(x_pre, cache=cache, slot_idx=0, use_cache=True)
        _ = layer(x_tok, cache=cache, slot_idx=0, use_cache=True)
    assert fused_calls == [(2, 4, 25, 16)]
    assert fla_chunk_calls == []
    if modeling._FLA_RECURRENT_GDN is not None:
        assert rec_calls == [(2, 1, 4, 16)]

    # BF16 auto routes to K1-winner fla on CUDA (falling back to orrery_fused if fla absent)
    fused_calls.clear()
    fla_chunk_calls.clear()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        _ = layer(x_pre)
    if modeling._FLA_CHUNK_GDN is not None and not fused_mod._is_hip_runtime():
        assert fla_chunk_calls == [(2, 25, 4, 16)]
        assert fused_calls == []
    else:
        assert fused_calls == [(2, 4, 25, 16)]

    # Explicit orrery_fused always dispatches to first-party fused_chunkwise_gated_deltanet even in BF16
    fused_calls.clear()
    fla_chunk_calls.clear()
    set_deltanet_backend(model, "orrery_fused")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        _ = layer(x_pre)
    assert fused_calls == [(2, 4, 25, 16)]
    assert fla_chunk_calls == []

    # Without fla available on CUDA, BF16 auto falls back to orrery_fused
    if modeling._FLA_CHUNK_GDN is not None:
        fused_calls.clear()
        monkeypatch.setattr(modeling, "_FLA_CHUNK_GDN", None)
        set_deltanet_backend(model, "auto")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            _ = layer(x_pre)
        assert fused_calls == [(2, 4, 25, 16)]

    fused_calls.clear()
    fla_chunk_calls.clear()
    set_deltanet_backend(model, "eager")
    with torch.no_grad():
        _ = layer(x_pre)
    assert fused_calls == []
    assert fla_chunk_calls == []


@pytest.mark.parametrize("device", _devices_to_test(), ids=lambda d: d.type)
def test_boundary_deliberation_and_gradient_checkpointing_parity(device: torch.device):
    """3:1 hybrid with BoundaryDeliberationLoop + gradient_checkpointing must match eager & compile cleanly."""
    torch.manual_seed(21)
    cfg = _make_hybrid_cfg(
        num_trunk_layers=8,
        trunk_layer_types=build_v3_hybrid_layer_types(8, ratio=3),
        deltanet_chunk_size=16,
        deltanet_head_dim=16,
        use_span_delta=True,
        span_max_len=16,
        delta_rank=16,
        use_boundary_deliberation=True,
        adaptive_loop_range=(2, 6),
        deliberation_max_steps=3,
        adaptive_msg_rank=16,
        adaptive_threshold=0.0,
        deliberation_boundary_ids=[5, 6],
        use_pkm_memory=True,
        pkm_subkeys=16,
        pkm_top_k=4,
        pkm_dim=32,
        pkm_device="cpu",
        use_key_ridge_vault=True,
        use_line_critic=True,
        mental_compiler_hidden_dim=32,
        mtp_steps=2,
    )
    m_fused = OrreryForCausalLM(cfg).to(device)
    m_eager = OrreryForCausalLM(cfg).to(device)
    m_eager.load_state_dict(m_fused.state_dict())

    for m in (m_fused, m_eager):
        m.train()
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    set_deltanet_backend(m_fused, "orrery_fused")
    set_deltanet_backend(m_eager, "eager")

    ids = torch.randint(3, 120, (2, 37), device=device)
    ids[:, 20:26] = ids[:, 4:10]
    mask = torch.ones_like(ids)
    mask[1, :5] = 0
    labels = ids.clone()
    labels[mask == 0] = -100

    out_f = m_fused(input_ids=ids, attention_mask=mask, labels=labels)
    out_e = m_eager(input_ids=ids, attention_mask=mask, labels=labels)
    assert torch.allclose(out_f.ce_loss, out_e.ce_loss, atol=5e-4, rtol=5e-4)
    assert torch.allclose(out_f.ponder_loss, out_e.ponder_loss, atol=5e-4, rtol=5e-4)
    assert torch.allclose(out_f.loss, out_e.loss, atol=5e-4, rtol=5e-4)

    out_f.loss.backward()
    out_e.loss.backward()
    p_e = dict(m_eager.named_parameters())
    for name, p in m_fused.named_parameters():
        if p.grad is not None and p_e[name].grad is not None:
            pg = p.grad.coalesce().to_dense() if p.grad.is_sparse else p.grad
            eg = p_e[name].grad.coalesce().to_dense() if p_e[name].grad.is_sparse else p_e[name].grad
            diff = float((pg - eg).abs().max().item())
            assert diff < 2e-3, f"{device.type} grad mismatch on {name}: {diff}"

    if device.type == "cuda":
        # Verify torch.compile + BF16 autocast forward/backward on a hybrid block:
        # inductor on CUDA/Triton, aot_eager on ROCm/HIP via custom_op + register_fake.
        compile_backend = "inductor" if fused_mod._HAS_TRITON else "aot_eager"
        m_comp = OrreryForCausalLM(_make_hybrid_cfg(num_trunk_layers=4, deltanet_chunk_size=16)).cuda().train()
        set_deltanet_backend(m_comp, "orrery_fused")
        for i in range(len(m_comp.model.trunk)):
            m_comp.model.trunk[i] = torch.compile(m_comp.model.trunk[i], backend=compile_backend)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss_c = m_comp(input_ids=ids, attention_mask=mask, labels=labels).loss
        assert torch.isfinite(loss_c)
        loss_c.backward()
        gdn = m_comp.model.trunk[0]._orig_mod.mixer
        assert gdn.A_log.grad is not None and torch.isfinite(gdn.A_log.grad).all()


@pytest.mark.parametrize("with_v3_pillars", [False, True])
def test_save_pretrained_bundles_fused_deltanet_and_reload_parity(tmp_path: Path, with_v3_pillars: bool):
    """save_pretrained must bundle fused_deltanet*.py for deltanet models and reload with exact logit parity."""
    torch.manual_seed(33)
    extra = (
        dict(
            use_span_delta=True,
            span_max_len=16,
            delta_rank=16,
            use_boundary_deliberation=True,
            adaptive_loop_range=(1, 3),
            deliberation_max_steps=2,
            adaptive_threshold=0.5,
            deliberation_boundary_ids=[5, 6],
            use_pkm_memory=True,
            pkm_subkeys=16,
            pkm_top_k=4,
            pkm_dim=32,
            use_key_ridge_vault=True,
            use_line_critic=True,
            mental_compiler_hidden_dim=32,
        )
        if with_v3_pillars
        else {}
    )
    cfg = _make_hybrid_cfg(num_trunk_layers=4, deltanet_chunk_size=16, **extra)
    model = OrreryForCausalLM(cfg).eval()
    ckpt_dir = tmp_path / f"hybrid_v3_{with_v3_pillars}"
    model.save_pretrained(ckpt_dir, safe_serialization=True)

    assert (ckpt_dir / "configuration_orrery.py").is_file()
    assert (ckpt_dir / "modeling_orrery.py").is_file()
    assert (ckpt_dir / "fused_deltanet.py").is_file()
    if (Path(modeling.__file__).resolve().with_name("fused_deltanet_hip.py")).is_file():
        assert (ckpt_dir / "fused_deltanet_hip.py").is_file()

    prompt = torch.randint(3, 120, (1, 18))
    with torch.no_grad():
        ref_logits = model(input_ids=prompt).logits
        ref_gen = model.generate(input_ids=prompt[:, :8], max_new_tokens=10, do_sample=False, eos_token_id=None, pad_token_id=0)

    ref_file = tmp_path / f"ref_{with_v3_pillars}.pt"
    torch.save({"prompt": prompt, "ref_logits": ref_logits.cpu(), "ref_gen": ref_gen.cpu()}, ref_file)
    probe_script = tmp_path / f"probe_{with_v3_pillars}.py"
    probe_script.write_text(
        f"""
import torch
from transformers import AutoConfig, AutoModelForCausalLM

ref = torch.load(r'{ref_file}', map_location='cpu', weights_only=True)
cfg = AutoConfig.from_pretrained(r'{ckpt_dir}', trust_remote_code=True, local_files_only=True)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
m = AutoModelForCausalLM.from_pretrained(r'{ckpt_dir}', trust_remote_code=True, local_files_only=True).to(dev).eval()
prompt = ref['prompt'].to(dev)
with torch.no_grad():
    logits = m(input_ids=prompt).logits.cpu()
    gen = m.generate(input_ids=prompt[:, :8], max_new_tokens=10, do_sample=False, eos_token_id=None, pad_token_id=0).cpu()
diff = float((logits - ref['ref_logits']).abs().max().item())
print('RELOAD_MAX_DIFF:', diff)
assert diff < 1e-4, diff
assert torch.equal(gen, ref['ref_gen'])
""",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    if not CUDA:
        env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, str(probe_script)],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "RELOAD_MAX_DIFF:" in proc.stdout


@needs_cuda
def test_windows_msvc_sanitization_survives_polluted_cc(monkeypatch):
    """Sanitizer must recover cleanly if CC/CXX is polluted (e.g. CC=claude.exe)."""
    if os.name != "nt":
        pytest.skip("Windows-specific MSVC sanitization check")
    monkeypatch.setenv("CC", "claude.exe")
    monkeypatch.setenv("CXX", "claude.exe")
    fused_mod._ensure_windows_triton_msvc_env()
    assert "CC" not in os.environ and "CXX" not in os.environ
    q, k, v, la, beta, s0 = _make_gdn_inputs(1, 2, 32, 16, torch.device("cuda"), seed=55)
    out, sf = fused_chunkwise_gated_deltanet(q, k, v, la, beta, initial_state=s0, chunk_size=16, output_final_state=True)
    assert torch.isfinite(out).all() and torch.isfinite(sf).all()


def test_k2_explicit_orrery_fused_raises_without_triton_and_logs_auto_once(monkeypatch, caplog):
    """K2: Explicit orrery_fused raises RuntimeError with _TRITON_IMPORT_ERROR; auto logs once per run."""
    monkeypatch.setattr(fused_mod, "_HAS_TRITON", False)
    monkeypatch.setattr(fused_mod, "_TRITON_IMPORT_ERROR", "ImportError: simulated triton unavailable")
    monkeypatch.setattr(fused_mod, "_is_hip_runtime", lambda: False)
    assert fused_deltanet_backend("cuda") == "torch_fallback"
    with pytest.raises(RuntimeError, match="simulated triton unavailable"):
        fused_mod.require_accelerated_backend("cuda")

    if CUDA:
        cfg = _make_hybrid_cfg(num_trunk_layers=1, trunk_layer_types=["deltanet"], deltanet_chunk_size=16, deltanet_head_dim=16)
        layer = GatedDeltaNetAttention(cfg).cuda()
        layer.deltanet_backend = "orrery_fused"
        x = torch.randn(1, 24, cfg.hidden_size, device="cuda")
        with pytest.raises(RuntimeError, match="simulated triton unavailable"):
            _ = layer(x)

    modeling._LOGGED_AUTO_BACKENDS.clear()
    with caplog.at_level(logging.INFO, logger="orrery.modeling_orrery"):
        cfg_cpu = _make_hybrid_cfg(num_trunk_layers=1, trunk_layer_types=["deltanet"], deltanet_chunk_size=16, deltanet_head_dim=16)
        layer_cpu = GatedDeltaNetAttention(cfg_cpu).eval()
        assert layer_cpu._fused_deltanet_mod is not None
        x_cpu = torch.randn(1, 20, cfg_cpu.hidden_size)
        with torch.no_grad():
            _ = layer_cpu(x_cpu)
            _ = layer_cpu(x_cpu)
    auto_msgs = [r.message for r in caplog.records if "resolved to" in r.message]
    assert len(auto_msgs) == 1


def test_k3_int64_index_guard_and_kernel_sources():
    """K3: Host offset guard detects >2^31 boundary and all 6 Triton kernels widen indices to tl.int64."""
    small = fused_mod.compute_state_index_stats(1, 12, 16, 64, 64)
    assert small["exceeds_int32"] is False and small["index_dtype"] == "int64"
    large = fused_mod.compute_state_index_stats(1, 16, 32768, 64, 64)
    assert large["max_s_all_elems"] == 2**31
    assert large["exceeds_int32"] is True and large["index_dtype"] == "int64"

    if fused_mod._HAS_TRITON:
        for k_name in (
            "_precompute_vec_kernel",
            "_precompute_m_qk_kernel",
            "_wy_solve_fwd_kernel",
            "_wy_solve_bwd_kernel",
            "_inter_chunk_scan_fwd_kernel",
            "_inter_chunk_scan_bwd_kernel",
        ):
            src = inspect.getsource(getattr(fused_mod, k_name).fn)
            assert "tl.int64" in src, f"{k_name} missing tl.int64 widening"


@needs_cuda
def test_k3_cuda_state_offset_over_2e31_no_wraparound():
    """K3: Real RTX 5070 Ti CUDA test with S_all > 2^31 float32 elems (>8.00 GiB) matches PyTorch ref cleanly."""
    gc.collect()
    torch.cuda.empty_cache()
    free_bytes, _ = torch.cuda.mem_get_info()
    # Need ~12.4 GiB: S_all=8.008 GiB + W/U0/K_end/U_all = 4 * 1.001 GiB + workspace
    if free_bytes < 13 * (1024**3):
        pytest.skip(f"Need >=13 GiB free VRAM for >2^31 state test, have {free_bytes / (1024**3):.2f} GiB")

    # BH * N * D * D = 65600 * 2 * 128 * 128 = 2,149,580,800 > 2^31 (2,147,483,648)
    BH, N, C, D = 65600, 2, 16, 128
    assert BH * N * D * D > (1 << 31)
    dev = torch.device("cuda")
    S_all = U_all = W = U0 = K_end = S0 = S_final = gamma_end = None
    try:
        W = torch.randn((BH, N, C, D), device=dev, dtype=torch.float32) * 0.05
        U0 = torch.randn((BH, N, C, D), device=dev, dtype=torch.float32) * 0.2
        K_end = torch.randn((BH, N, C, D), device=dev, dtype=torch.float32) * 0.05
        gamma_end = torch.full((BH, N), 0.9, device=dev, dtype=torch.float32)
        S0 = torch.randn((BH, D, D), device=dev, dtype=torch.float32) * 0.05

        if fused_mod._HAS_TRITON:
            S_all = torch.empty((BH, N, D, D), device=dev, dtype=torch.float32)
            U_all = torch.empty((BH, N, C, D), device=dev, dtype=torch.float32)
            S_final = torch.empty((BH, D, D), device=dev, dtype=torch.float32)
            BV, num_v_tiles, num_warps, num_stages = fused_mod._triton_scan_launch_params(C, D)
            fused_mod._inter_chunk_scan_fwd_kernel[(BH, num_v_tiles)](
                W, U0, K_end, gamma_end, S0, S_all, U_all, S_final,
                N=N, C=C, D=D, BV=BV, num_warps=num_warps, num_stages=num_stages,
            )
            torch.cuda.synchronize()
        elif fused_mod._is_hip_runtime():
            hip_mod = fused_mod._load_hip_backend(optional=False)
            S_all, U_all, S_final = hip_mod.inter_chunk_scan_fwd_hip(W, U0, K_end, gamma_end, S0)
            torch.cuda.synchronize()
        else:
            pytest.skip("Requires Triton or HIP kernel backend for >2^31 state offset test")

        # Compare high-index tail chunks strictly past element offset 2^31 against PyTorch reference
        tail = slice(BH - 4, BH)
        assert (BH - 4) * N * D * D > (1 << 31)
        s_ref, u_ref, sf_ref = fused_mod._inter_chunk_scan_fwd_torch(
            W[tail], U0[tail], K_end[tail], gamma_end[tail], S0[tail]
        )
        s_diff = float((S_all[tail] - s_ref).abs().max().item())
        u_diff = float((U_all[tail] - u_ref).abs().max().item())
        sf_diff = float((S_final[tail] - sf_ref).abs().max().item())
        assert max(s_diff, u_diff, sf_diff) < 1e-4, f">2^31 offset mismatch: S={s_diff}, U={u_diff}, Sf={sf_diff}"
    finally:
        del S_all, U_all, W, U0, K_end, S0, S_final, gamma_end
        gc.collect()
        torch.cuda.empty_cache()


@needs_cuda
@pytest.mark.parametrize("seq_len", [4096, 16384])
def test_k4_bf16_long_context_no_drift_vs_fp64(seq_len: int):
    """K4: BF16 fused kernel keeps kk in FP32 so mean relative error vs FP64 is <=1e-2 and flat with T."""
    dev = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(404 + seq_len)
    B, H, D, C = 1, 2, 64, 64
    base_k = F.normalize(torch.randn(B, H, 1, D, generator=g), p=2, dim=-1)
    k32 = F.normalize(base_k + 0.08 * torch.randn(B, H, seq_len, D, generator=g), p=2, dim=-1).to(dev)
    q32 = F.normalize(torch.randn(B, H, seq_len, D, generator=g), p=2, dim=-1).to(dev)
    v32 = torch.randn(B, H, seq_len, D, generator=g).to(dev)
    la32 = torch.full((B, H, seq_len), -0.0005 if seq_len >= 16384 else -0.001, device=dev, dtype=torch.float32)
    beta32 = (0.1 + 1.8 * torch.rand(B, H, seq_len, generator=g)).to(device=dev, dtype=torch.float32)

    with torch.no_grad():
        out_bf16, sf_bf16 = fused_chunkwise_gated_deltanet(
            q32.bfloat16(), k32.bfloat16(), v32.bfloat16(), la32, beta32, chunk_size=C, output_final_state=True
        )
        # Exact FP64 recurrence
        S = torch.zeros(B, H, D, D, device=dev, dtype=torch.float64)
        qf, kf, vf = q32.bfloat16().double(), k32.bfloat16().double(), v32.bfloat16().double()
        af, bf = torch.exp(la32.double()), beta32.double()
        outs = []
        for t in range(seq_len):
            S_d = af[:, :, t, None, None] * S
            pred = torch.einsum("bhdk,bhd->bhk", S_d, kf[:, :, t, :])
            u_t = bf[:, :, t, None] * (vf[:, :, t, :] - pred)
            S = S_d + torch.einsum("bhd,bhk->bhdk", kf[:, :, t, :], u_t)
            outs.append(torch.einsum("bhdk,bhd->bhk", S, qf[:, :, t, :]))
        out_64 = torch.stack(outs, dim=2)
    diff = (out_bf16.double() - out_64).abs()
    mean_rel = float((diff.mean() / out_64.abs().mean().clamp(min=1e-6)).item())
    sf_rel = float(((sf_bf16.double() - S).abs().mean() / S.abs().mean().clamp(min=1e-6)).item())
    assert torch.isfinite(diff).all()
    assert mean_rel <= 1e-2, f"T={seq_len} BF16 mean_rel={mean_rel}"
    assert sf_rel <= 1e-2, f"T={seq_len} BF16 sf_rel={sf_rel}"


@needs_cuda
@pytest.mark.parametrize("seq_len", [1000, 4097])
def test_k5_long_non_multiple_strict_5e5_parity_cuda(seq_len: int):
    """K5: Strict <=5e-5 FP32 parity across all 6 grads at non-multiple T in {1000, 4097}."""
    dev = torch.device("cuda")
    q, k, v, la, beta, s0 = _make_gdn_inputs(1, 2, seq_len, 32, dev, correlated=True, with_initial_state=True, seed=seq_len)
    gen = torch.Generator(device=dev).manual_seed(seq_len + 17)
    g_out = torch.randn(q.shape, generator=gen, device=dev, dtype=q.dtype)
    g_sf = torch.randn(s0.shape, generator=gen, device=dev, dtype=s0.dtype)
    ref_layer = _reference_layer_for(32, 64, dev)

    qr, kr, vr, lar, br, s0r = _clone_grad_inputs(q, k, v, la, beta, s0)
    out_r, sf_r = ref_layer._step_recurrent(qr, kr, vr, torch.exp(lar), br, s0r)
    ((out_r * g_out).sum() + (sf_r * g_sf).sum()).backward()

    qf, kf, vf, laf, bf, s0f = _clone_grad_inputs(q, k, v, la, beta, s0)
    out_f, sf_f = fused_chunkwise_gated_deltanet(qf, kf, vf, laf, bf, initial_state=s0f, chunk_size=64, output_final_state=True)
    ((out_f * g_out).sum() + (sf_f * g_sf).sum()).backward()

    for name, got, ref in [
        ("out", out_f, out_r),
        ("sf", sf_f, sf_r),
        ("dq", qf.grad, qr.grad),
        ("dk", kf.grad, kr.grad),
        ("dv", vf.grad, vr.grad),
        ("dla", laf.grad, lar.grad),
        ("db", bf.grad, br.grad),
        ("ds0", s0f.grad, s0r.grad),
    ]:
        diff = float((got - ref).abs().max().item())
        assert torch.allclose(got, ref, atol=5e-5, rtol=5e-5), f"T={seq_len} {name} diff={diff}"


def test_k5_cpu_triton_interpret_exercises_all_6_kernels():
    """K5: Run all 6 Triton kernels on CPU with TRITON_INTERPRET=1 and check <5e-5 parity across all 6 grads."""
    if not fused_mod._HAS_TRITON:
        pytest.skip("Triton required for TRITON_INTERPRET=1 CPU parity test")
    probe = f"""
import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TRITON_INTERPRET'] = '1'
sys.path.insert(0, r'{ROOT}')
import torch, torch.nn.functional as F
import orrery.fused_deltanet as fd
from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import GatedDeltaNetAttention

assert not torch.cuda.is_available()
assert fd._HAS_TRITON
fd.fused_deltanet_backend = lambda _d=None: 'triton'

B, H, T, C, D = 1, 2, 77, 32, 16
g = torch.Generator().manual_seed(505)
q = F.normalize(torch.randn(B, H, T, D, generator=g), p=2, dim=-1)
k = F.normalize(torch.randn(B, H, 1, D, generator=g) + 0.08 * torch.randn(B, H, T, D, generator=g), p=2, dim=-1)
v = torch.randn(B, H, T, D, generator=g)
la = -F.softplus(torch.randn(B, H, T, generator=g))
beta = torch.rand(B, H, T, generator=g) * 1.9
s0 = torch.randn(B, H, D, D, generator=g) * 0.1
g_out = torch.randn_like(q)
g_sf = torch.randn_like(s0)

cfg = OrreryConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_trunk_layers=1,
    num_attention_heads=2, num_key_value_heads=1, head_dim=16, deltanet_heads=2,
    deltanet_head_dim=16, deltanet_chunk_size=C, trunk_layer_types=['deltanet'], use_engram=False, num_experts=1)
ref_layer = GatedDeltaNetAttention(cfg)
qr, kr, vr, lar, br, s0r = [x.detach().clone().requires_grad_(True) for x in (q, k, v, la, beta, s0)]
out_r, sf_r = ref_layer._step_recurrent(qr, kr, vr, torch.exp(lar), br, s0r)
((out_r * g_out).sum() + (sf_r * g_sf).sum()).backward()

qf, kf, vf, laf, bf, s0f = [x.detach().clone().requires_grad_(True) for x in (q, k, v, la, beta, s0)]
out_f, sf_f = fd.fused_chunkwise_gated_deltanet(qf, kf, vf, laf, bf, initial_state=s0f, chunk_size=C, output_final_state=True)
((out_f * g_out).sum() + (sf_f * g_sf).sum()).backward()

diffs = {{n: float((a - b).abs().max()) for n, a, b in [
    ('out', out_f, out_r), ('sf', sf_f, sf_r), ('dq', qf.grad, qr.grad), ('dk', kf.grad, kr.grad),
    ('dv', vf.grad, vr.grad), ('dla', laf.grad, lar.grad), ('db', bf.grad, br.grad), ('ds0', s0f.grad, s0r.grad),
]}}
print('INTERP_DIFFS:', diffs)
assert max(diffs.values()) < 5e-5, diffs
"""
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["TRITON_INTERPRET"] = "1"
    proc = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=True)
    assert "INTERP_DIFFS:" in proc.stdout


@needs_cuda
def test_k6_dynamo_explain_zero_graph_breaks_and_compile_parity():
    """K6: Hybrid OrreryBlock on CUDA achieves graph_break_count==0 and compile fwd/bwd parity."""
    cfg = _make_hybrid_cfg(num_trunk_layers=2, trunk_layer_types=["deltanet", "gqa"], deltanet_chunk_size=16, deltanet_head_dim=32, hidden_size=64, intermediate_size=128, deltanet_heads=2, num_attention_heads=2, num_key_value_heads=1, head_dim=32)
    m = OrreryForCausalLM(cfg).cuda().train()
    set_deltanet_backend(m, "orrery_fused")
    blk = m.model.trunk[0]
    assert isinstance(blk.mixer._fused_deltanet_mod, types.ModuleType)

    x = torch.randn(2, 32, cfg.hidden_size, device="cuda", dtype=torch.float32, requires_grad=True)
    cos = torch.ones(1, 32, 32, device="cuda", dtype=torch.float32)
    sin = torch.zeros(1, 32, 32, device="cuda", dtype=torch.float32)
    exp = torch._dynamo.explain(blk)(x, cos, sin)
    assert exp.graph_break_count == 0, f"Expected 0 graph breaks, got {exp.graph_break_count}: {exp.break_reasons}"

    compile_backend = "inductor" if fused_mod._HAS_TRITON else "aot_eager"
    blk_opt = torch.compile(blk, backend=compile_backend)
    x_e = x.detach().clone().requires_grad_(True)
    x_c = x.detach().clone().requires_grad_(True)
    y_e, _ = blk(x_e, cos, sin)
    y_c, _ = blk_opt(x_c, cos, sin)
    assert float((y_e.detach() - y_c.detach()).abs().max()) < 5e-5
    y_e.square().sum().backward()
    e_grads = {n: p.grad.detach().clone() for n, p in blk.named_parameters() if p.grad is not None}
    blk.zero_grad(set_to_none=True)
    y_c.square().sum().backward()
    c_grads = {n: p.grad.detach().clone() for n, p in blk.named_parameters() if p.grad is not None}
    assert float((x_e.grad - x_c.grad).abs().max()) < 1e-4
    for n, eg in e_grads.items():
        assert float((eg - c_grads[n]).abs().max()) < 1e-4, f"Compiled grad mismatch on {n}"


@pytest.mark.parametrize("device", _devices_to_test(), ids=lambda d: d.type)
def test_k7_extreme_negative_log_alpha_inf_finite_and_accurate(device: torch.device):
    """K7: log_alpha=-inf at interior position remains finite and matches FP32/FP64 reset recurrence."""
    torch.manual_seed(707)
    B, H, T, C, D = 1, 2, 24, 16, 16
    q = F.normalize(torch.randn(B, H, T, D, device=device), p=2, dim=-1)
    k = F.normalize(torch.randn(B, H, T, D, device=device), p=2, dim=-1)
    v = torch.randn(B, H, T, D, device=device)
    la = -0.1 * torch.ones(B, H, T, device=device, dtype=torch.float32)
    la[:, :, 5] = float("-inf")
    la[:, :, 11] = -60.0
    beta = torch.full((B, H, T), 0.7, device=device, dtype=torch.float32)
    s0 = torch.randn(B, H, D, D, device=device, dtype=torch.float32) * 0.2

    qf, kf, vf, laf, bf, s0f = _clone_grad_inputs(q, k, v, la, beta, s0)
    out_f, sf_f = fused_chunkwise_gated_deltanet(qf, kf, vf, laf, bf, initial_state=s0f, chunk_size=C, output_final_state=True)
    loss_f = out_f.square().sum() + sf_f.square().sum()
    loss_f.backward()
    for t in (out_f, sf_f, qf.grad, kf.grad, vf.grad, laf.grad, bf.grad, s0f.grad):
        assert t is not None and torch.isfinite(t).all()

    ref_layer = _reference_layer_for(D, C, device)
    qr, kr, vr, lar, br, s0r = _clone_grad_inputs(q, k, v, la, beta, s0)
    out_r, sf_r = ref_layer._step_recurrent(qr, kr, vr, torch.exp(lar.clamp(min=-1.0e4, max=0.0)), br, s0r)
    (out_r.square().sum() + sf_r.square().sum()).backward()
    assert float((out_f[:, :, :5] - out_r[:, :, :5]).abs().max().item()) < 5e-5
    assert float((out_f - out_r).abs().max().item()) < 3e-3
    assert float((sf_f - sf_r).abs().max().item()) < 3e-3


@needs_cuda
def test_a11_teacher_forced_4k_vs_step_decode_parity_cuda():
    """A11: Teacher-forced chunkwise prefill at T=4096 matches step-by-step cached decode logits."""
    torch.manual_seed(1111)
    dev = torch.device("cuda")
    cfg = _make_hybrid_cfg(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_trunk_layers=4,
        trunk_layer_types=build_v3_hybrid_layer_types(4, ratio=3),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        deltanet_heads=4,
        deltanet_head_dim=32,
        deltanet_chunk_size=64,
        max_position_embeddings=4096,
    )
    model = OrreryForCausalLM(cfg).to(dev).eval()
    set_deltanet_backend(model, "orrery_fused")
    ids = torch.randint(3, 250, (1, 4096), device=dev)
    with torch.no_grad():
        full_tail = model(input_ids=ids, use_cache=False, logits_to_keep=16).logits
        pre = model(input_ids=ids[:, :4080], use_cache=True, logits_to_keep=1)
        cache = pre.past_key_values
        dec_parts = []
        for t in range(4080, 4096):
            st = model(input_ids=ids[:, t : t + 1], past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = st.past_key_values
            dec_parts.append(st.logits)
        dec_tail = torch.cat(dec_parts, dim=1)
    diff = float((full_tail - dec_tail).abs().max().item())
    assert diff < 1e-3, f"T=4096 teacher-forced vs step-decode max diff={diff}"


def test_k6_hip_custom_ops_registered_and_aot_eager_ready():
    """K6/P5: All 4 HIP ops are registered as torch.library.custom_op with fake kernels and compile via aot_eager."""
    import orrery.fused_deltanet_hip as hip_mod

    assert hip_mod._HAS_CUSTOM_OP is True
    for op_name in (
        "wy_solve_fwd_hip",
        "wy_solve_bwd_hip",
        "inter_chunk_scan_fwd_hip",
        "inter_chunk_scan_bwd_hip",
    ):
        assert hasattr(torch.ops.orrery, op_name), f"Missing torch.ops.orrery.{op_name}"

    if CUDA and fused_mod._is_hip_runtime():
        dev = torch.device("cuda")
        torch.manual_seed(606)
        cfg = _make_hybrid_cfg(
            num_trunk_layers=2,
            trunk_layer_types=["deltanet", "gqa"],
            deltanet_chunk_size=16,
            deltanet_head_dim=32,
            hidden_size=64,
            intermediate_size=128,
            deltanet_heads=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=32,
        )
        m = OrreryForCausalLM(cfg).to(dev).train()
        set_deltanet_backend(m, "orrery_fused")
        blk = m.model.trunk[0]
        x = torch.randn(2, 32, cfg.hidden_size, device=dev, dtype=torch.float32, requires_grad=True)
        cos = torch.ones(1, 32, 32, device=dev, dtype=torch.float32)
        sin = torch.zeros(1, 32, 32, device=dev, dtype=torch.float32)
        exp = torch._dynamo.explain(blk)(x, cos, sin)
        assert exp.graph_break_count == 0, exp.break_reasons

        blk_aot = torch.compile(blk, backend="aot_eager")
        x_e = x.detach().clone().requires_grad_(True)
        x_c = x.detach().clone().requires_grad_(True)
        y_e, _ = blk(x_e, cos, sin)
        y_c, _ = blk_aot(x_c, cos, sin)
        assert float((y_e.detach() - y_c.detach()).abs().max()) < 5e-5
        y_e.square().sum().backward()
        e_grads = {n: p.grad.detach().clone() for n, p in blk.named_parameters() if p.grad is not None}
        blk.zero_grad(set_to_none=True)
        y_c.square().sum().backward()
        c_grads = {n: p.grad.detach().clone() for n, p in blk.named_parameters() if p.grad is not None}
        assert float((x_e.grad - x_c.grad).abs().max()) < 1e-4
        for n, eg in e_grads.items():
            assert float((eg - c_grads[n]).abs().max()) < 1e-4, f"HIP aot_eager grad mismatch on {n}"
