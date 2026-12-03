"""Tests for Orrery-Zero fused chunkwise-WY GatedDeltaNet kernels and modeling integration."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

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
    q, k, v, la, beta, s0 = _make_gdn_inputs(
        B, H, seq_len, head_dim, device, correlated=correlated, with_initial_state=True, seed=chunk_size * 100 + head_dim + seq_len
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

    tol = 5e-4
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
        assert diff_r < tol, f"{device.type} C={chunk_size} D={head_dim} T={seq_len} corr={correlated} {name} vs recurrent: {diff_r}"
        assert diff_c < tol, f"{device.type} C={chunk_size} D={head_dim} T={seq_len} corr={correlated} {name} vs chunkwise: {diff_c}"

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
        assert diff < 5e-4, f"D=128 C={chunk_size} {name} diff={diff}"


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
    """Verify auto -> orrery_fused for seq>1, _FLA_RECURRENT_GDN for seq=1, eager -> native."""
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
    with torch.no_grad():
        _ = layer(x_pre, cache=cache, slot_idx=0, use_cache=True)
        _ = layer(x_tok, cache=cache, slot_idx=0, use_cache=True)
    assert fused_calls == [(2, 4, 25, 16)]
    if modeling._FLA_RECURRENT_GDN is not None:
        assert rec_calls == [(2, 1, 4, 16)]

    fused_calls.clear()
    set_deltanet_backend(model, "eager")
    with torch.no_grad():
        _ = layer(x_pre)
    assert fused_calls == []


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
            diff = float((p.grad - p_e[name].grad).abs().max().item())
            assert diff < 2e-3, f"{device.type} grad mismatch on {name}: {diff}"

    if device.type == "cuda":
        # Also verify torch.compile + BF16 autocast forward/backward on a hybrid block
        # (ROCm Windows lacks Triton and torch 2.9.1 AOTAutograd hits a transpose view issue
        # across graph breaks, so use "eager" when _HAS_TRITON is False).
        compile_backend = "inductor" if fused_mod._HAS_TRITON else "eager"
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
