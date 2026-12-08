"""CPU-only RED/GREEN tests for R2 Windows ROCm RX 9060 XT speedup fixes, opt-in HIP ops, and Node1 profiler.

Covers:
  - Tier 0 Fix 1: ROCm ``--intra-doc-backend auto`` selects ``flex`` when Triton + self-check pass, with safe fallback.
  - Tier 0 Fix 2: Zero-checkpoint chunked linear cross-entropy on ROCm (eliminates nested ``checkpoint()`` loop).
  - Tier 0 Fix 3: Functional ``v_first`` threading under activation checkpointing (zero ``attn_ctx.v_first`` reads or
    mutations inside ``torch.utils.checkpoint.checkpoint``, plus compiled+checkpointed parity).
  - Tier 1 opt-in ``orrery/fused_rocm_ops.py``: Residual+RMSNorm, QK-Norm+RoPE, SwiGLU, dynamic ``gcnArchName``,
    HIP C++ kernel manifest (zero hardcoded ``gfx1201``), ``enable_rocm_fused_ops``, ``configure_rocm_tunableop``.
  - Minimal opt-in wiring in ``orrery/train_lm.py`` + ``PYTORCH_HIP_ALLOC_CONF`` support + byte-identical defaults.
  - Standalone ``orrery/tools/profile_node1_9060xt.py``: ``CM_PROB_PHANTOM`` PCIe parser + ``--dry-run`` JSON/MD output.
"""
from __future__ import annotations

import inspect
import json
import re
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import orrery.fused_rocm_ops as rocm_ops  # noqa: E402
import orrery.modeling_orrery as modeling  # noqa: E402
import orrery.train_lm as train_lm  # noqa: E402
from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.modeling_orrery import (  # noqa: E402
    GroupedQueryAttention,
    OrreryBlock,
    OrreryForCausalLM,
    RMSNorm,
    SwiGLUFFN,
    _AttnForwardCtx,
    apply_rope,
    configure_intra_doc_backend,
    set_intra_doc_backend,
)
from orrery.tools import profile_node1_9060xt as profiler  # noqa: E402

BOS = 1


def _tiny_model(*, layer_types: list[str] | None = None, intra_doc: bool = True, vres: bool = True) -> OrreryForCausalLM:
    lt = layer_types or ["gqa", "gqa", "gqa"]
    cfg = OrreryConfig.minimal_pretrain_core(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_trunk_layers=len(lt),
        trunk_layer_types=lt,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        deltanet_heads=2,
        deltanet_head_dim=16,
        deltanet_chunk_size=8,
        max_position_embeddings=64,
        bos_token_id=BOS,
        intra_doc_mask=intra_doc,
        attn_value_residual=vres,
        use_chunked_ce=True,
    )
    torch.manual_seed(0)
    return OrreryForCausalLM(cfg).train()


def _packed_ids(batch: int = 2, seq: int = 16, vocab: int = 64) -> torch.Tensor:
    gen = torch.Generator().manual_seed(11)
    ids = torch.randint(2, vocab, (batch, seq), generator=gen)
    ids[:, 0] = BOS
    ids[0, 6] = BOS
    ids[1, 9] = BOS
    return ids


def _gqa_backends(model: torch.nn.Module) -> set[str]:
    return {m.intra_doc_backend for m in model.modules() if isinstance(m, GroupedQueryAttention)}


# =============================================================================
# Tier 0 Fix 1: ROCm --intra-doc-backend auto -> flex (with safe fallback)
# =============================================================================
def test_rocm_auto_resolves_to_flex_when_triton_and_selfcheck_pass(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.2", raising=False)
    monkeypatch.setattr(modeling, "_triton_importable", lambda: True)
    seen = {}

    def fake_selfcheck(h, kv, d, dev, **kw):
        seen["args"] = (h, kv, d, str(dev), kw)
        return {"ok": True, "max_rel_err": 0.0025}

    model = _tiny_model()
    info = configure_intra_doc_backend(model, "auto", "cuda", selfcheck=fake_selfcheck, check_shape=(2, 128))
    assert info["requested"] == "auto"
    assert info["resolved"] == "flex"
    assert info["fallback_reason"] is None
    assert info["selfcheck"] == {"ok": True, "max_rel_err": 0.0025}
    assert seen["args"] == (4, 2, 8, "cuda", {"batch": 2, "seq_len": 128})
    assert _gqa_backends(model) == {"flex"}


def test_rocm_auto_falls_back_to_sdpa_without_triton_or_on_failed_selfcheck(monkeypatch, caplog):
    monkeypatch.setattr(torch.version, "hip", "7.2", raising=False)
    model = _tiny_model()

    # Missing triton -> sdpa with explicit fallback reason and warning
    monkeypatch.setattr(modeling, "_triton_importable", lambda: False)
    with caplog.at_level("WARNING", logger="orrery.modeling_orrery"):
        no_triton = configure_intra_doc_backend(model, "auto", "cuda")
    assert no_triton["resolved"] == "sdpa"
    assert "triton" in (no_triton["fallback_reason"] or "")
    assert _gqa_backends(model) == {"sdpa"}
    assert any("falling back" in rec.message for rec in caplog.records)

    # Triton present, selfcheck fails -> sdpa with reason preserved
    monkeypatch.setattr(modeling, "_triton_importable", lambda: True)
    bad = configure_intra_doc_backend(
        model, "auto", "cuda", selfcheck=lambda *a, **k: {"ok": False, "reason": "relative error exceeded"}
    )
    assert bad["resolved"] == "sdpa"
    assert "relative error exceeded" in (bad["fallback_reason"] or "")
    assert _gqa_backends(model) == {"sdpa"}

    # Triton present, no ROCm GPU available and no selfcheck override -> safe fallback (never crashes)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    no_dev = configure_intra_doc_backend(model, "auto", "cuda")
    assert no_dev["resolved"] == "sdpa"
    assert "not available" in (no_dev["fallback_reason"] or "")
    assert _gqa_backends(model) == {"sdpa"}


def test_cuda_and_cpu_auto_resolution_unchanged(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    called = []
    model = _tiny_model()
    cuda_info = configure_intra_doc_backend(model, "auto", "cuda", selfcheck=lambda *a, **k: called.append(1))
    assert cuda_info["resolved"] == "flex" and cuda_info["selfcheck"] is None and not called
    cpu_info = configure_intra_doc_backend(model, "auto", "cpu", selfcheck=lambda *a, **k: called.append(1))
    assert cpu_info["resolved"] == "sdpa" and cpu_info["selfcheck"] is None and not called


# =============================================================================
# Tier 0 Fix 2: Zero-checkpoint chunked linear cross-entropy on ROCm
# =============================================================================
@pytest.mark.parametrize("softcap", [0.0, 30.0])
@pytest.mark.parametrize("z_loss", [False, True])
def test_rocm_chunked_lm_loss_uses_zero_checkpoint_path_and_matches_reference(monkeypatch, softcap, z_loss):
    monkeypatch.setattr(torch.version, "hip", "7.2", raising=False)
    monkeypatch.setattr(modeling, "_FLA_FLCE", None)
    monkeypatch.setattr(modeling, "_fused_ce_device", lambda t: True)

    # Forbid torch.utils.checkpoint.checkpoint anywhere during ROCm _chunked_lm_loss!
    def forbid_checkpoint(*args, **kwargs):
        raise AssertionError("ROCm _chunked_lm_loss must not invoke torch.utils.checkpoint.checkpoint")

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", forbid_checkpoint)

    torch.manual_seed(17)
    n, d, v = 80, 24, 53
    h0 = torch.randn(n, d)
    w0 = torch.randn(v, d)
    y = torch.randint(0, v, (n,))
    y[0] = -100
    y[33] = -100

    # Reference full-logit evaluation
    h_ref = h0.clone().requires_grad_(True)
    w_ref = w0.clone().requires_grad_(True)
    logits = F.linear(h_ref, w_ref)
    if softcap > 0.0:
        logits = softcap * torch.tanh(logits / softcap)
    valid = (y != -100).sum().clamp(min=1)
    ce_ref = F.cross_entropy(logits.float(), y, ignore_index=-100, reduction="sum") / valid
    if z_loss:
        lse = torch.logsumexp(logits.float(), dim=-1)
        z_ref = (lse.square() * (y != -100).float()).sum() / valid
        (0.5 * ce_ref + 1e-3 * z_ref).backward()
    else:
        (0.5 * ce_ref).backward()

    # ROCm zero-checkpoint path (multi-chunk: chunk_size=24 -> 4 chunks)
    h_got = h0.clone().requires_grad_(True)
    w_got = w0.clone().requires_grad_(True)
    res = modeling._chunked_lm_loss(h_got, w_got, y, chunk_size=24, softcap=softcap, z_loss=z_loss)
    if z_loss:
        ce_got, z_got = res
        assert torch.allclose(ce_got, ce_ref, rtol=1e-5, atol=1e-5)
        assert torch.allclose(z_got, z_ref, rtol=1e-5, atol=1e-5)
        (0.5 * ce_got + 1e-3 * z_got).backward()
    else:
        assert torch.allclose(res, ce_ref, rtol=1e-5, atol=1e-5)
        (0.5 * res).backward()

    assert torch.allclose(h_got.grad, h_ref.grad, rtol=1e-4, atol=1e-5)
    assert torch.allclose(w_got.grad, w_ref.grad, rtol=1e-4, atol=1e-5)


def test_chunked_linear_ce_edge_cases_and_bf16():
    torch.manual_seed(3)
    d, v = 16, 37

    # All-ignored targets: exact 0 loss and finite 0 gradients (no NaN)
    h = torch.randn(20, d, requires_grad=True)
    w = torch.randn(v, d, requires_grad=True)
    y_ign = torch.full((20,), -100, dtype=torch.long)
    ce, z = rocm_ops.chunked_linear_cross_entropy(h, w, y_ign, chunk_size=8, softcap=30.0, z_loss=True)
    assert float(ce.detach()) == 0.0 and float(z.detach()) == 0.0
    (ce + 0.1 * z).backward()
    assert torch.isfinite(h.grad).all() and float(h.grad.abs().max()) == 0.0
    assert torch.isfinite(w.grad).all() and float(w.grad.abs().max()) == 0.0

    # Empty sequence (N = 0)
    h0 = torch.empty(0, d, requires_grad=True)
    w0 = torch.randn(v, d, requires_grad=True)
    y0 = torch.empty(0, dtype=torch.long)
    ce0 = rocm_ops.chunked_linear_cross_entropy(h0, w0, y0, chunk_size=8)
    assert float(ce0.detach()) == 0.0
    ce0.backward()
    assert h0.grad.shape == (0, d) and float(w0.grad.abs().max()) == 0.0

    # Partial requires_grad: only w requires grad
    h_frozen = torch.randn(30, d, requires_grad=False)
    w_only = torch.randn(v, d, requires_grad=True)
    y_mix = torch.randint(0, v, (30,))
    loss_w = rocm_ops.chunked_linear_cross_entropy(h_frozen, w_only, y_mix, chunk_size=12, softcap=20.0)
    loss_w.backward()
    assert h_frozen.grad is None and w_only.grad is not None and torch.isfinite(w_only.grad).all()

    # BF16 numerical parity
    hb = torch.randn(40, d, dtype=torch.bfloat16)
    wb = torch.randn(v, d, dtype=torch.bfloat16)
    yb = torch.randint(0, v, (40,))
    h_b1, w_b1 = hb.clone().requires_grad_(True), wb.clone().requires_grad_(True)
    l_got = rocm_ops.chunked_linear_cross_entropy(h_b1, w_b1, yb, chunk_size=16, softcap=30.0, force_reference=True)
    l_got.backward()
    h_b2, w_b2 = hb.clone().requires_grad_(True), wb.clone().requires_grad_(True)
    logits = F.linear(h_b2, w_b2).float()
    logits = 30.0 * torch.tanh(logits / 30.0)
    l_ref = F.cross_entropy(logits, yb, ignore_index=-100)
    l_ref.backward()
    assert torch.allclose(l_got, l_ref, rtol=1e-2, atol=1e-2)
    assert torch.allclose(h_b1.grad.float(), h_b2.grad.float(), rtol=3e-2, atol=3e-2)
    assert torch.allclose(w_b1.grad.float(), w_b2.grad.float(), rtol=3e-2, atol=3e-2)


def test_nvidia_cuda_and_cpu_chunked_lm_loss_do_not_call_rocm_path(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    called = []
    monkeypatch.setattr(rocm_ops, "chunked_linear_cross_entropy", lambda *a, **k: called.append(1))
    h = torch.randn(24, 16, requires_grad=True)
    w = torch.randn(32, 16, requires_grad=True)
    y = torch.randint(0, 32, (24,))
    loss = modeling._chunked_lm_loss(h, w, y, chunk_size=12)
    loss.backward()
    assert called == []


# =============================================================================
# Tier 0 Fix 3: Functional v_first threading (zero mutation inside checkpoint)
# =============================================================================
def test_checkpointed_value_residual_never_reads_or_mutates_attn_ctx_v_first_inside_checkpoint(monkeypatch):
    ids = _packed_ids()

    # Reference without checkpointing
    ref_model = _tiny_model(intra_doc=True, vres=True)
    set_intra_doc_backend(ref_model, "sdpa")
    ref_out = ref_model(input_ids=ids, labels=ids)
    ref_out.loss.backward()
    ref_loss = ref_out.loss.detach().clone()
    ref_grads = {n: p.grad.detach().clone() for n, p in ref_model.named_parameters()}

    # Instrument checkpoint + _AttnForwardCtx attribute access to catch any v_first read/write inside checkpoint
    model = _tiny_model(intra_doc=True, vres=True)
    set_intra_doc_backend(model, "sdpa")
    model.model.gradient_checkpointing = True

    in_ckpt = {"depth": 0}
    violations: list[str] = []
    orig_checkpoint = torch.utils.checkpoint.checkpoint
    orig_setattr = _AttnForwardCtx.__setattr__
    orig_getattribute = _AttnForwardCtx.__getattribute__

    def tracked_checkpoint(fn, *args, **kwargs):
        def wrapped(*w_args, **w_kwargs):
            in_ckpt["depth"] += 1
            try:
                return fn(*w_args, **w_kwargs)
            finally:
                in_ckpt["depth"] -= 1

        return orig_checkpoint(wrapped, *args, **kwargs)

    def tracked_setattr(self, name, value):
        if name == "v_first" and in_ckpt["depth"] > 0:
            violations.append("write:v_first")
        return orig_setattr(self, name, value)

    def tracked_getattribute(self, name):
        if name == "v_first" and in_ckpt["depth"] > 0:
            violations.append("read:v_first")
        return orig_getattribute(self, name)

    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", tracked_checkpoint)
    monkeypatch.setattr(_AttnForwardCtx, "__setattr__", tracked_setattr)
    monkeypatch.setattr(_AttnForwardCtx, "__getattribute__", tracked_getattribute)

    out = model(input_ids=ids, labels=ids)
    out.loss.backward()

    assert violations == [], f"attn_ctx.v_first touched inside checkpoint closure: {violations}"
    assert torch.allclose(out.loss.detach(), ref_loss, rtol=1e-6, atol=1e-6)
    for name, ref_g in ref_grads.items():
        got_g = dict(model.named_parameters())[name].grad
        assert torch.allclose(got_g, ref_g, rtol=1e-5, atol=1e-6), name


def test_compiled_checkpointed_blocks_with_value_residual_and_hybrid_deltanet():
    ids = _packed_ids()
    for lt, intra_doc in ((["gqa", "gqa", "gqa"], True), (["deltanet", "gqa", "deltanet", "gqa"], False)):
        ref = _tiny_model(layer_types=lt, intra_doc=intra_doc, vres=True)
        set_intra_doc_backend(ref, "sdpa")
        r_out = ref(input_ids=ids, labels=ids)
        r_out.loss.backward()
        r_loss = r_out.loss.detach().clone()
        r_grads = {n: p.grad.detach().clone() for n, p in ref.named_parameters()}

        model = _tiny_model(layer_types=lt, intra_doc=intra_doc, vres=True)
        set_intra_doc_backend(model, "sdpa")
        model.model.gradient_checkpointing = True
        try:
            for i in range(len(model.model.trunk)):
                model.model.trunk[i] = torch.compile(model.model.trunk[i], dynamic=False, backend="aot_eager")
            for _ in range(2):  # 2 steps ensure no recompile / recompute CheckpointError
                model.zero_grad(set_to_none=True)
                out = model(input_ids=ids, labels=ids)
                out.loss.backward()
        finally:
            torch._dynamo.reset()

        got_grads = {n.replace("._orig_mod", ""): p.grad.detach().clone() for n, p in model.named_parameters()}
        assert torch.allclose(out.loss.detach(), r_loss, rtol=1e-5, atol=1e-5)
        for n, rg in r_grads.items():
            assert torch.allclose(got_grads[n], rg, rtol=1e-5, atol=1e-5), (lt, n)


# =============================================================================
# Tier 1: Opt-in fused_rocm_ops parity, dynamic arch, HIP manifest, TunableOp
# =============================================================================
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_residual_rmsnorm_fwd_bwd_parity(dtype):
    torch.manual_seed(5)
    x0 = torch.randn(2, 12, 32, dtype=dtype)
    r0 = torch.randn(2, 12, 32, dtype=dtype)
    w0 = torch.randn(32, dtype=torch.float32)

    norm = RMSNorm(32, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(w0)

    x1, r1 = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True)
    h_ref = x1 + r1
    y_ref = norm(h_ref)
    (h_ref.float().sum() * 0.3 + y_ref.float().sum()).backward()

    x2, r2, w2 = x0.clone().requires_grad_(True), r0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    h_got, y_got = rocm_ops.fused_residual_rmsnorm(x2, r2, w2, eps=1e-6, force_reference=True)
    (h_got.float().sum() * 0.3 + y_got.float().sum()).backward()

    tol = 1e-5 if dtype == torch.float32 else 2e-2
    assert h_got.dtype == h_ref.dtype and y_got.dtype == y_ref.dtype
    assert torch.allclose(h_got.float(), h_ref.float(), rtol=tol, atol=tol)
    assert torch.allclose(y_got.float(), y_ref.float(), rtol=tol, atol=tol)
    assert torch.allclose(x2.grad.float(), x1.grad.float(), rtol=tol, atol=tol)
    assert torch.allclose(r2.grad.float(), r1.grad.float(), rtol=tol, atol=tol)
    assert torch.allclose(w2.grad.float(), norm.weight.grad.float(), rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("cos_batch", [1, 2])
def test_fused_qknorm_rope_fwd_bwd_parity(dtype, cos_batch):
    torch.manual_seed(6)
    B, Hq, Hkv, T, D = 2, 4, 2, 10, 16
    q0 = torch.randn(B, Hq, T, D, dtype=dtype)
    k0 = torch.randn(B, Hkv, T, D, dtype=dtype)
    qw0 = torch.randn(D, dtype=torch.float32)
    kw0 = torch.randn(D, dtype=torch.float32)
    angles = torch.randn(cos_batch, T, D)
    cos = angles.cos().to(dtype)
    sin = angles.sin().to(dtype)

    qn_mod, kn_mod = RMSNorm(D, eps=1e-6), RMSNorm(D, eps=1e-6)
    with torch.no_grad():
        qn_mod.weight.copy_(qw0)
        kn_mod.weight.copy_(kw0)

    q1, k1 = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True)
    qr_ref = apply_rope(qn_mod(q1), cos, sin)
    kr_ref = apply_rope(kn_mod(k1), cos, sin)
    (qr_ref.float().pow(2).sum() + kr_ref.float().pow(2).sum()).backward()

    q2, k2 = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True)
    qw2, kw2 = qw0.clone().requires_grad_(True), kw0.clone().requires_grad_(True)
    qr_got, kr_got = rocm_ops.fused_qknorm_rope(q2, k2, qw2, kw2, cos, sin, eps=1e-6, force_reference=True)
    (qr_got.float().pow(2).sum() + kr_got.float().pow(2).sum()).backward()

    tol = 1e-5 if dtype == torch.float32 else 2e-2
    assert qr_got.dtype == qr_ref.dtype and kr_got.dtype == kr_ref.dtype
    assert torch.allclose(qr_got.float(), qr_ref.float(), rtol=tol, atol=tol)
    assert torch.allclose(kr_got.float(), kr_ref.float(), rtol=tol, atol=tol)
    assert torch.allclose(q2.grad.float(), q1.grad.float(), rtol=tol, atol=tol)
    assert torch.allclose(k2.grad.float(), k1.grad.float(), rtol=tol, atol=tol)
    assert torch.allclose(qw2.grad.float(), qn_mod.weight.grad.float(), rtol=tol, atol=tol)
    assert torch.allclose(kw2.grad.float(), kn_mod.weight.grad.float(), rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_swiglu_fwd_bwd_parity(dtype):
    torch.manual_seed(7)
    g0 = torch.randn(2, 8, 64, dtype=dtype)
    u0 = torch.randn(2, 8, 64, dtype=dtype)

    g1, u1 = g0.clone().requires_grad_(True), u0.clone().requires_grad_(True)
    y_ref = F.silu(g1) * u1
    y_ref.float().sum().backward()

    g2, u2 = g0.clone().requires_grad_(True), u0.clone().requires_grad_(True)
    y_got = rocm_ops.fused_swiglu(g2, u2, force_reference=True)
    y_got.float().sum().backward()

    tol = 1e-5 if dtype == torch.float32 else 2e-2
    assert torch.allclose(y_got.float(), y_ref.float(), rtol=tol, atol=tol)
    assert torch.allclose(g2.grad.float(), g1.grad.float(), rtol=tol, atol=tol)
    assert torch.allclose(u2.grad.float(), u1.grad.float(), rtol=tol, atol=tol)


def test_enable_rocm_fused_ops_opt_in_e2e_parity_and_default_off():
    ids = _packed_ids()
    ref_model = _tiny_model()
    set_intra_doc_backend(ref_model, "sdpa")
    # Default must be OFF on every compatible module
    for m in ref_model.modules():
        if isinstance(m, (OrreryBlock, GroupedQueryAttention, SwiGLUFFN)):
            assert m._rocm_fused_ops is False

    ref_keys = set(ref_model.state_dict().keys())
    ref_out = ref_model(input_ids=ids, labels=ids)
    ref_out.loss.backward()
    ref_grads = {n: p.grad.detach().clone() for n, p in ref_model.named_parameters()}

    fused_model = _tiny_model()
    set_intra_doc_backend(fused_model, "sdpa")
    info = rocm_ops.enable_rocm_fused_ops(fused_model)
    assert info["enabled"] is True and info["blocks"] == 3 and info["gqa"] == 3 and info["swiglu"] == 3
    assert set(fused_model.state_dict().keys()) == ref_keys  # runtime-only attribute, zero state_dict drift

    fused_out = fused_model(input_ids=ids, labels=ids)
    fused_out.loss.backward()
    assert torch.allclose(fused_out.loss.detach(), ref_out.loss.detach(), rtol=1e-5, atol=1e-5)
    for n, rg in ref_grads.items():
        fg = dict(fused_model.named_parameters())[n].grad
        assert torch.allclose(fg, rg, rtol=1e-5, atol=1e-5), n


def test_dynamic_gcn_arch_parsing_and_hip_kernel_manifest_no_hardcoded_gfx1201():
    assert rocm_ops.parse_gcn_arch_name("gfx1200") == "gfx1200"
    assert rocm_ops.parse_gcn_arch_name("gfx1200:xnack-") == "gfx1200"
    assert rocm_ops.parse_gcn_arch_name("gfx1100:sramecc-") == "gfx1100"
    with pytest.raises(RuntimeError):
        rocm_ops.parse_gcn_arch_name("")

    # Never hardcode gfx1201 in new ROCm modules or profiler
    for rel in ("orrery/fused_rocm_ops.py", "orrery/tools/profile_node1_9060xt.py"):
        src = (ROOT / rel).read_text(encoding="utf-8")
        assert "gfx1201" not in src, f"Hardcoded gfx1201 found in {rel}"

    # Every declared kernel name must appear as an extern "C" __global__ symbol in _HIP_KERNEL_SOURCE
    for kname in rocm_ops._KERNEL_NAMES:
        assert re.search(rf'extern\s+"C"\s+__global__\s+void\s+{re.escape(kname)}\s*\(', rocm_ops._HIP_KERNEL_SOURCE), kname


def test_configure_rocm_tunableop_and_train_lm_cli_and_alloc_conf(tmp_path):
    env: dict[str, str] = {}
    csv_path = tmp_path / "tunableop_results.csv"
    applied = rocm_ops.configure_rocm_tunableop(csv_path, tuning=True, max_tuning_ms=45, environ=env)
    assert applied["PYTORCH_TUNABLEOP_ENABLED"] == "1"
    assert applied["PYTORCH_TUNABLEOP_TUNING"] == "1"
    assert applied["PYTORCH_TUNABLEOP_FILENAME"] == str(csv_path)
    assert applied["PYTORCH_TUNABLEOP_MAX_TUNING_DURATION_MS"] == "45"
    assert applied["TORCH_BLAS_PREFER_HIPBLASLT"] == "1"
    assert applied["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] == "1"
    assert env == applied

    # CLI flags default OFF / None
    parser = train_lm.build_arg_parser()
    defaults = parser.parse_args([])
    assert defaults.rocm_fused_ops is False
    assert defaults.tunableop_file is None
    assert defaults.tunableop_tuning is False

    parsed = parser.parse_args(["--rocm-fused-ops", "--tunableop-file", str(csv_path), "--tunableop-tuning"])
    assert parsed.rocm_fused_ops is True
    assert parsed.tunableop_file == csv_path
    assert parsed.tunableop_tuning is True

    # alloc_conf_warning accepts PYTORCH_HIP_ALLOC_CONF as well as PYTORCH_CUDA_ALLOC_CONF
    assert train_lm.alloc_conf_warning(torch.device("cuda"), {"PYTORCH_HIP_ALLOC_CONF": "expandable_segments:True"}) is None
    assert train_lm.alloc_conf_warning(torch.device("cuda"), {}) is not None


def test_modeling_orrery_keeps_remote_code_static_import_invariant():
    src = (ROOT / "orrery" / "modeling_orrery.py").read_text(encoding="utf-8")
    assert not re.search(r"^\s*from\s+\.fused_rocm_ops\s+import\b", src, re.MULTILINE)


# =============================================================================
# Standalone Node1 profiler: CM_PROB_PHANTOM filter & --dry-run JSON/MD schema
# =============================================================================
def test_parse_windows_pnp_pcie_json_filters_cm_prob_phantom_and_flags_degraded():
    sample = json.dumps(
        [
            {
                "FriendlyName": "AMD Radeon RX 9060 XT",
                "InstanceId": "PCI\\VEN_1002&DEV_7590&SUBSYS_0001",
                "Status": "OK",
                "Present": True,
                "ProblemCode": 0,
                "CurrentLinkSpeed": 4,
                "CurrentLinkWidth": 4,
                "MaxLinkSpeed": 4,
                "MaxLinkWidth": 4,
            },
            {
                "FriendlyName": "Ghost OCuLink GPU",
                "InstanceId": "PCI\\VEN_1002&DEV_7590&SUBSYS_GHOST",
                "Status": "Unknown",
                "Present": True,
                "ProblemCode": 45,  # CM_PROB_PHANTOM must be skipped
                "CurrentLinkSpeed": 1,
                "CurrentLinkWidth": 1,
                "MaxLinkSpeed": 4,
                "MaxLinkWidth": 4,
            },
            {
                "FriendlyName": "Disconnected Display",
                "InstanceId": "PCI\\VEN_1002&DEV_0000",
                "Status": "Error",
                "Present": False,
                "ProblemCode": 0,
                "CurrentLinkSpeed": 3,
                "CurrentLinkWidth": 4,
                "MaxLinkSpeed": 4,
                "MaxLinkWidth": 4,
            },
            {
                "FriendlyName": "Degraded OCuLink GPU",
                "InstanceId": "PCI\\VEN_1002&DEV_7590&SUBSYS_DEG",
                "Status": "OK",
                "Present": True,
                "ProblemCode": 0,
                "CurrentLinkSpeed": 3,
                "CurrentLinkWidth": 4,
                "MaxLinkSpeed": 4,
                "MaxLinkWidth": 4,
            },
        ]
    )
    devs = profiler.parse_windows_pnp_pcie_json(sample)
    assert [d["name"] for d in devs] == ["AMD Radeon RX 9060 XT", "Degraded OCuLink GPU"]
    assert devs[0]["theoretical_unidir_gbs"] == pytest.approx(7.88, rel=1e-2)
    assert devs[0]["degraded"] is False
    assert devs[1]["degraded"] is True
    assert devs[1]["current_gts"] == 8.0 and devs[1]["max_gts"] == 16.0


def test_profile_node1_9060xt_dry_run_emits_valid_strict_json_and_markdown(tmp_path):
    out_json = tmp_path / "profile.json"
    out_md = tmp_path / "profile.md"
    rc = profiler.main(
        [
            "--dry-run",
            "--preset",
            "zero-core-350m-gqa",
            "--steps",
            "1",
            "--out",
            str(out_json),
            "--markdown-out",
            str(out_md),
        ]
    )
    assert rc == 0
    raw = out_json.read_text(encoding="utf-8")
    data = json.loads(raw)
    # Re-serialize with allow_nan=False to confirm strict JSON compliance
    json.dumps(data, allow_nan=False)
    for key in (
        "schema_version",
        "timestamp_utc",
        "dry_run",
        "config",
        "environment",
        "pcie_link",
        "host_device_transfer",
        "gemm_matrix",
        "layer_breakdown",
        "compile_checkpoint_matrix",
        "recommendations",
    ):
        assert key in data, key
    assert data["dry_run"] is True
    assert data["config"]["preset"] == "zero-core-350m-gqa"
    assert len(data["gemm_matrix"]["bf16_shapes"]) == 5
    assert data["layer_breakdown"]["ce_zero_ckpt_ms"] is not None
    assert len(data["compile_checkpoint_matrix"]) == 4
    assert all(row["status"] == "ok" for row in data["compile_checkpoint_matrix"])
    md = out_md.read_text(encoding="utf-8")
    assert "# Node1 RX 9060 XT Profile Summary" in md
    assert "Layer / Op Breakdown" in md


# =============================================================================
# R2-impl-v2 surgical fixes: chunk=512 in-place dlogits, custom_op 0 graph breaks,
# and zero per-chunk [V, D] dw_c.float() temporary in CE backward
# =============================================================================
def test_v2_rocm_ce_default_chunk_size_512_and_prefer_liger_false(monkeypatch):
    assert rocm_ops.DEFAULT_ROCM_CE_CHUNK_SIZE == 512
    sig = inspect.signature(rocm_ops.chunked_linear_cross_entropy)
    assert sig.parameters["chunk_size"].default == 512
    assert sig.parameters["prefer_liger"].default is False

    seen: list[dict[str, object]] = []

    def spy_ce(flat_h, weight, flat_y, **kw):
        seen.append(dict(kw))
        return torch.zeros((), dtype=torch.float32, requires_grad=True)

    monkeypatch.setattr(torch.version, "hip", "7.2", raising=False)
    monkeypatch.setattr(modeling, "_FLA_FLCE", None)
    monkeypatch.setattr(modeling, "_fused_ce_device", lambda t: True)
    monkeypatch.setattr(rocm_ops, "chunked_linear_cross_entropy", spy_ce)

    h = torch.randn(32, 16, requires_grad=True)
    w = torch.randn(48, 16, requires_grad=True)
    y = torch.randint(0, 48, (32,))

    # Default config chunk_size=1024 is capped to 512 (32 MiB BF16 -> RDNA4 32 MB Infinity Cache)
    modeling._chunked_lm_loss(h, w, y, chunk_size=1024, softcap=30.0, z_loss=False)
    assert seen[-1]["chunk_size"] == 512
    assert seen[-1]["prefer_liger"] is False

    # Smaller explicit chunk_size is preserved
    modeling._chunked_lm_loss(h, w, y, chunk_size=24, softcap=0.0, z_loss=False)
    assert seen[-1]["chunk_size"] == 24
    assert seen[-1]["prefer_liger"] is False


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("softcap", [0.0, 30.0])
def test_v2_ce_inplace_dlogits_overwrite_and_hip_kernel_barrier(dtype, softcap):
    torch.manual_seed(41)
    logits = torch.randn(16, 48, dtype=dtype)
    ptr_before = logits.data_ptr()
    y = torch.randint(0, 48, (16,))
    y[2] = -100

    ce, z, dlogits = rocm_ops._ce_chunk_eval_and_grad(
        logits,
        y,
        softcap=softcap,
        scale_ce=1.0,
        scale_z=0.05,
        need_grad=True,
        use_hip_kernel=False,
    )
    assert dlogits is not None
    assert dlogits.data_ptr() == ptr_before, "dlogits must overwrite logits_raw in-place"
    assert torch.isfinite(ce) and torch.isfinite(z) and torch.isfinite(dlogits).all()

    # Verify HIP kernel supports aliasing safely (no __restrict__ on logits/dlogits_out + __syncthreads before overwrite)
    hip_src = rocm_ops._HIP_KERNEL_SOURCE
    m = re.search(r"online_ce_fwd_bwd_impl\s*\((.*?)\)\s*\{(.*?)extern\s+\"C\"\s+__global__\s+void\s+online_ce", hip_src, re.S)
    assert m is not None
    sig_txt, body_txt = m.group(1), m.group(2)
    assert "__restrict__ logits" not in sig_txt
    assert "__restrict__ dlogits_out" not in sig_txt
    sync_pos = body_txt.find("__syncthreads();")
    write_pos = body_txt.find("if (write_grad)")
    # The barrier before the second if (write_grad) must sit after tid == 0 target read and before write_grad loop
    tid0_pos = body_txt.find("ce_out[row] = lse - ly;")
    write_pos2 = body_txt.find("if (write_grad)", tid0_pos)
    sync_between = body_txt.find("__syncthreads();", tid0_pos, write_pos2)
    assert tid0_pos > 0 and write_pos2 > tid0_pos and sync_between != -1 and sync_pos >= 0 and write_pos >= 0

    # Verify HIP Python launch passes lc.data_ptr() in-place without allocating empty_like(lc)
    py_src = (ROOT / "orrery" / "fused_rocm_ops.py").read_text(encoding="utf-8")
    assert "dlogits = torch.empty_like(lc)" not in py_src


def test_v2_zero_dynamo_disable_and_zero_graph_breaks_under_fullgraph_compile(monkeypatch):
    py_src = (ROOT / "orrery" / "fused_rocm_ops.py").read_text(encoding="utf-8")
    assert "_dynamo_disable" not in py_src
    assert "dynamo.disable" not in py_src

    expected_ops = (
        "fused_residual_rmsnorm_fwd",
        "fused_residual_rmsnorm_bwd",
        "fused_qknorm_rope_fwd",
        "fused_qknorm_rope_bwd",
        "fused_swiglu_fwd",
        "fused_swiglu_bwd",
        "chunked_linear_ce_fwd",
        "chunked_linear_ce_zloss_fwd",
        "chunked_linear_ce_zloss_bwd",
    )
    for op_name in expected_ops:
        assert hasattr(torch.ops.orrery, op_name), f"Missing custom_op orrery::{op_name}"

    # Force dispatch through the custom_op path on CPU (fallback inside custom_op executes exact PyTorch math)
    monkeypatch.setattr(rocm_ops, "_can_use_hip_tensor", lambda t, force_reference=False: not force_reference)

    torch.manual_seed(55)
    try:
        # 1. Individual custom_op wrappers compile with fullgraph=True and 0 graph breaks (fwd + bwd)
        def _ops_chain(x, r, rw, q, k, qw, kw, cos, sin, g, u):
            h, y = rocm_ops.fused_residual_rmsnorm(x, r, rw, 1e-6)
            qo, ko = rocm_ops.fused_qknorm_rope(q, k, qw, kw, cos, sin, 1e-6)
            sg = rocm_ops.fused_swiglu(g, u)
            return h.float().sum() * 0.25 + y.float().sum() + qo.float().sum() + ko.float().sum() + sg.float().sum()

        x0 = torch.randn(2, 8, 32)
        r0 = torch.randn(2, 8, 32)
        rw0 = torch.randn(32)
        q0 = torch.randn(2, 4, 8, 8)
        k0 = torch.randn(2, 2, 8, 8)
        qw0 = torch.randn(8)
        kw0 = torch.randn(8)
        ang = torch.randn(2, 8, 8)
        cos0, sin0 = ang.cos(), ang.sin()
        g0 = torch.randn(2, 8, 64)
        u0 = torch.randn(2, 8, 64)

        ref_inputs = [t.clone().requires_grad_(True) for t in (x0, r0, rw0, q0, k0, qw0, kw0, g0, u0)]
        # Reference without custom_op
        ref_h, ref_y = rocm_ops.fused_residual_rmsnorm(ref_inputs[0], ref_inputs[1], ref_inputs[2], 1e-6, force_reference=True)
        ref_qo, ref_ko = rocm_ops.fused_qknorm_rope(
            ref_inputs[3], ref_inputs[4], ref_inputs[5], ref_inputs[6], cos0, sin0, 1e-6, force_reference=True
        )
        ref_sg = rocm_ops.fused_swiglu(ref_inputs[7], ref_inputs[8], force_reference=True)
        ref_loss = ref_h.float().sum() * 0.25 + ref_y.float().sum() + ref_qo.float().sum() + ref_ko.float().sum() + ref_sg.float().sum()
        ref_loss.backward()

        cmp_inputs = [t.clone().requires_grad_(True) for t in (x0, r0, rw0, q0, k0, qw0, kw0, g0, u0)]
        explained = torch._dynamo.explain(_ops_chain)(
            cmp_inputs[0], cmp_inputs[1], cmp_inputs[2],
            cmp_inputs[3], cmp_inputs[4], cmp_inputs[5], cmp_inputs[6],
            cos0, sin0, cmp_inputs[7], cmp_inputs[8],
        )
        assert explained.graph_break_count == 0, f"Unexpected graph breaks in custom_op chain: {explained.break_reasons}"

        compiled_chain = torch.compile(_ops_chain, fullgraph=True, dynamic=False, backend="aot_eager")
        got_loss = compiled_chain(
            cmp_inputs[0], cmp_inputs[1], cmp_inputs[2],
            cmp_inputs[3], cmp_inputs[4], cmp_inputs[5], cmp_inputs[6],
            cos0, sin0, cmp_inputs[7], cmp_inputs[8],
        )
        got_loss.backward()
        assert torch.allclose(got_loss.detach(), ref_loss.detach(), rtol=1e-5, atol=1e-5)
        for ri, ci in zip(ref_inputs, cmp_inputs):
            assert torch.allclose(ci.grad, ri.grad, rtol=1e-5, atol=1e-5)

        # 2. Full OrreryBlock with _rocm_fused_ops=True compiles with fullgraph=True and 0 graph breaks!
        torch._dynamo.reset()
        ids = _packed_ids()
        ref_model = _tiny_model(intra_doc=True, vres=True)
        set_intra_doc_backend(ref_model, "sdpa")
        ref_out = ref_model(input_ids=ids, labels=ids)
        ref_out.loss.backward()
        ref_grads = {n: p.grad.detach().clone() for n, p in ref_model.named_parameters()}

        model = _tiny_model(intra_doc=True, vres=True)
        set_intra_doc_backend(model, "sdpa")
        rocm_ops.enable_rocm_fused_ops(model)

        # Verify 0 graph breaks on block[0] directly via dynamo.explain
        ctx = model.model.prepare_ctx(ids)
        x_emb = model.model.embed(ctx).detach().requires_grad_(True)
        blk0 = model.model.trunk[0]
        blk_exp = torch._dynamo.explain(
            lambda h: blk0(h, cos=ctx.cos, sin=ctx.sin, cache=None, slot_idx=0, use_cache=False,
                           force_recurrent=False, cur_mask=ctx.cur_mask, kv_mask=ctx.kv_mask,
                           attn_ctx=ctx.attn_ctx, v_first_in=None, return_v_first=True)[0]
        )(x_emb)
        assert blk_exp.graph_break_count == 0, f"Unexpected graph breaks in OrreryBlock: {blk_exp.break_reasons}"

        torch._dynamo.reset()
        model.model.gradient_checkpointing = True
        for i in range(len(model.model.trunk)):
            model.model.trunk[i] = torch.compile(model.model.trunk[i], fullgraph=True, dynamic=False, backend="aot_eager")
        for _ in range(2):
            model.zero_grad(set_to_none=True)
            out = model(input_ids=ids, labels=ids)
            out.loss.backward()
        got_grads = {n.replace("._orig_mod", ""): p.grad.detach().clone() for n, p in model.named_parameters()}
        assert torch.allclose(out.loss.detach(), ref_out.loss.detach(), rtol=1e-5, atol=1e-5)
        for n, rg in ref_grads.items():
            assert torch.allclose(got_grads[n], rg, rtol=1e-5, atol=1e-5), n

        # 3. chunked_linear_cross_entropy compiles with fullgraph=True and 0 graph breaks (z_loss False & True)
        torch._dynamo.reset()
        h_ce = torch.randn(48, 16, requires_grad=True)
        w_ce = torch.randn(37, 16, requires_grad=True)
        y_ce = torch.randint(0, 37, (48,))
        ce_fn = torch.compile(
            lambda hh, ww: rocm_ops.chunked_linear_cross_entropy(hh, ww, y_ce, chunk_size=16, softcap=30.0, z_loss=False),
            fullgraph=True,
            dynamic=False,
            backend="aot_eager",
        )
        loss_ce = ce_fn(h_ce, w_ce)
        loss_ce.backward()
        assert h_ce.grad is not None and w_ce.grad is not None and torch.isfinite(h_ce.grad).all()

        h_z = h_ce.detach().clone().requires_grad_(True)
        w_z = w_ce.detach().clone().requires_grad_(True)
        z_fn = torch.compile(
            lambda hh, ww: rocm_ops.chunked_linear_cross_entropy(hh, ww, y_ce, chunk_size=16, softcap=30.0, z_loss=True),
            fullgraph=True,
            dynamic=False,
            backend="aot_eager",
        )
        ce_v, z_v = z_fn(h_z, w_z)
        (ce_v + 1e-3 * z_v).backward()
        assert h_z.grad is not None and w_z.grad is not None and torch.isfinite(w_z.grad).all()
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("chunk_size", [16, 4])  # <=8 chunks (addmm_) and >8 chunks (dw_buf + in-place add_)
@pytest.mark.parametrize("z_loss", [False, True])
def test_v2_ce_backward_eliminates_per_chunk_fp32_dw_temporary(monkeypatch, chunk_size, z_loss):
    torch.manual_seed(63)
    n, d, v = 40, 16, 37
    h0 = torch.randn(n, d, dtype=torch.bfloat16)
    w0 = torch.randn(v, d, dtype=torch.float32)  # FP32 master weight under BF16 autocast
    y = torch.randint(0, v, (n,))
    y[0] = -100

    # Spy on Tensor.float() calls inside CE: must NEVER materialize a [V, D] fp32 temp per chunk!
    orig_float = torch.Tensor.float
    vd_float_calls: list[tuple[int, ...]] = []

    def spy_float(self, *args, **kwargs):
        if tuple(self.shape) == (v, d):
            vd_float_calls.append(tuple(self.shape))
        return orig_float(self, *args, **kwargs)

    # Reference under bf16 autocast
    h_ref = h0.clone().requires_grad_(True)
    w_ref = w0.clone().requires_grad_(True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        logits_ref = F.linear(h_ref, w_ref)
    logits_f = 30.0 * torch.tanh(logits_ref.float() / 30.0)
    valid = (y != -100).sum().clamp(min=1)
    ce_ref = F.cross_entropy(logits_f, y, ignore_index=-100, reduction="sum") / valid
    if z_loss:
        z_ref = (torch.logsumexp(logits_f, dim=-1).square() * (y != -100).float()).sum() / valid
        (ce_ref + 1e-3 * z_ref).backward()
    else:
        ce_ref.backward()

    h_got = h0.clone().requires_grad_(True)
    w_got = w0.clone().requires_grad_(True)
    monkeypatch.setattr(torch.Tensor, "float", spy_float)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        res = rocm_ops.chunked_linear_cross_entropy(
            h_got, w_got, y, chunk_size=chunk_size, softcap=30.0, z_loss=z_loss, force_reference=True
        )
    if z_loss:
        ce_got, z_got = res
        (ce_got + 1e-3 * z_got).backward()
    else:
        ce_got = res
        ce_got.backward()
    monkeypatch.undo()

    # Zero per-chunk dw_c.float() temporaries (the old code called dw_c.float() once per chunk = 3 or 10 times!)
    assert vd_float_calls == [], f"Unexpected [V, D] Tensor.float() temporary allocations: {vd_float_calls}"
    assert torch.allclose(ce_got.detach(), ce_ref.detach(), rtol=1e-2, atol=1e-2)
    assert torch.allclose(h_got.grad.float(), h_ref.grad.float(), rtol=3e-2, atol=3e-2)
    assert torch.allclose(w_got.grad.float(), w_ref.grad.float(), rtol=3e-2, atol=3e-2)
