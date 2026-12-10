"""T5 tests: blockwise INT8 Muon momentum state, footprint, convergence, and checkpoint roundtrips.

All tests run on CPU (no GPU, no network).
"""
from __future__ import annotations

import copy
import io
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

PKG_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.modeling_orrery import OrreryForCausalLM  # noqa: E402
from orrery.muon import (  # noqa: E402
    DEFAULT_MUON_INT8_BLOCK_SIZE,
    HybridMuonAdamW,
    SNOOOuterOptimizer,
    dequantize_blockwise_int8,
    quantize_blockwise_int8,
    resolve_state_dtype,
)
from orrery.sparseloco import damp_optimizer_first_moments  # noqa: E402


def _tiny_cfg(**overrides) -> OrreryConfig:
    base = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        num_attention_heads=4,
        num_key_value_heads=2,
        use_loop_cond=False,
        use_engram=False,
        logit_softcap=0.0,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        use_chunked_ce=False,
    )
    base.update(overrides)
    return OrreryConfig(**base)


# ---------------------------------------------------------------------------------------------------------------
# 1. Blockwise INT8 quantize / dequantize unit tests
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(64, 64), (96, 64), (101, 43), (0, 64)])
def test_quantize_dequantize_blockwise_int8_accuracy_and_shapes(shape):
    torch.manual_seed(7)
    x = torch.randn(shape, dtype=torch.float32) * 0.25
    q, scales = quantize_blockwise_int8(x, block_size=DEFAULT_MUON_INT8_BLOCK_SIZE)
    assert q.shape == shape and q.dtype == torch.int8
    assert scales.dtype == torch.float32
    expected_blocks = (x.numel() + DEFAULT_MUON_INT8_BLOCK_SIZE - 1) // DEFAULT_MUON_INT8_BLOCK_SIZE
    assert scales.shape == (expected_blocks,)

    recon = dequantize_blockwise_int8(q, scales, block_size=DEFAULT_MUON_INT8_BLOCK_SIZE)
    assert recon.shape == shape and recon.dtype == torch.float32
    if x.numel() > 0:
        rel_l2 = float((recon - x).norm() / x.norm().clamp(min=1e-12))
        assert rel_l2 < 0.015, rel_l2


def test_quantize_blockwise_int8_zero_block_outlier_isolation_and_nonfinite_safety():
    # Block 0: all zeros; Block 1: huge outlier 1e8; Block 2: tiny 1e-6 signal; Block 3: non-finite values.
    bs = 2048
    x = torch.zeros(4 * bs, dtype=torch.float32)
    g = torch.Generator().manual_seed(11)
    x[bs : 2 * bs] = torch.randn(bs, generator=g)
    x[bs] = 1e8
    x[2 * bs : 3 * bs] = torch.randn(bs, generator=g) * 1e-6
    x[3 * bs] = float("inf")
    x[3 * bs + 1] = float("-inf")
    x[3 * bs + 2] = float("nan")

    q, scales = quantize_blockwise_int8(x, block_size=bs)
    assert torch.isfinite(scales).all()
    assert (scales > 0.0).all()
    assert float(scales[0]) == 1.0
    assert torch.equal(q[:bs], torch.zeros(bs, dtype=torch.int8))
    assert float(scales[3]) == 1.0

    recon = dequantize_blockwise_int8(q, scales, block_size=bs)
    assert torch.isfinite(recon).all()
    assert torch.equal(recon[:bs], torch.zeros(bs, dtype=torch.float32))
    # Tiny block 2 is completely isolated from the 1e8 outlier in block 1!
    rel_err_b2 = float((recon[2 * bs : 3 * bs] - x[2 * bs : 3 * bs]).norm() / x[2 * bs : 3 * bs].norm())
    assert rel_err_b2 < 0.015, rel_err_b2


def test_resolve_state_dtype_keeps_int8_opt_in_only():
    assert resolve_state_dtype("fp32") == torch.float32
    assert resolve_state_dtype("bf16") == torch.bfloat16
    assert resolve_state_dtype("int8", allow_int8=True) == torch.int8
    assert resolve_state_dtype(torch.int8, allow_int8=True) == torch.int8
    with pytest.raises(ValueError, match="state dtype"):
        resolve_state_dtype("int8")


# ---------------------------------------------------------------------------------------------------------------
# 2. HybridMuonAdamW(state_dtype="int8"): byte footprint, small-param retention, and GQA slice updates
# ---------------------------------------------------------------------------------------------------------------


def test_int8_muon_state_layout_and_byte_footprint():
    torch.manual_seed(17)
    cfg = _tiny_cfg(hidden_size=128, intermediate_size=256, num_attention_heads=4, num_key_value_heads=2)
    models = {}
    opts = {}
    for sdt in ("fp32", "bf16", "int8"):
        torch.manual_seed(17)
        m = OrreryForCausalLM(cfg).float()
        opt = HybridMuonAdamW.from_model(
            m, adam_lr=1e-3, muon_lr=4e-3, normuon=True, optim_state_dtype=sdt
        )
        x = torch.randint(3, 120, (2, 16), generator=torch.Generator().manual_seed(3))
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            m(input_ids=x, labels=x).loss.backward()
            opt.step()
        models[sdt] = m
        opts[sdt] = opt

    opt_i8 = opts["int8"]
    muon_bytes_fp32 = 0
    muon_bytes_bf16 = 0
    muon_bytes_int8 = 0
    saw_int8 = 0
    for g32, g16, g8 in zip(opts["fp32"].param_groups, opts["bf16"].param_groups, opt_i8.param_groups):
        for p32, p16, p8 in zip(g32["params"], g16["params"], g8["params"]):
            st8 = opt_i8.state[p8]
            if g8.get("use_muon"):
                if p8.numel() >= DEFAULT_MUON_INT8_BLOCK_SIZE:
                    assert "momentum_buffer_int8" in st8
                    assert "momentum_buffer_scales" in st8
                    assert st8["momentum_buffer_block_size"] == DEFAULT_MUON_INT8_BLOCK_SIZE
                    assert "momentum_buffer" not in st8
                    assert st8["momentum_buffer_int8"].dtype == torch.int8
                    assert st8["momentum_buffer_scales"].dtype == torch.float32
                    saw_int8 += 1
                    muon_bytes_int8 += (
                        st8["momentum_buffer_int8"].numel() * st8["momentum_buffer_int8"].element_size()
                        + st8["momentum_buffer_scales"].numel() * st8["momentum_buffer_scales"].element_size()
                    )
                    muon_bytes_fp32 += (
                        opts["fp32"].state[p32]["momentum_buffer"].numel()
                        * opts["fp32"].state[p32]["momentum_buffer"].element_size()
                    )
                    muon_bytes_bf16 += (
                        opts["bf16"].state[p16]["momentum_buffer"].numel()
                        * opts["bf16"].state[p16]["momentum_buffer"].element_size()
                    )
                if "normuon_v" in st8:
                    assert st8["normuon_v"].dtype == torch.bfloat16
            else:
                assert st8["exp_avg"].dtype == torch.float32
                assert st8["exp_avg_sq"].dtype == torch.float32

    assert saw_int8 > 0
    assert muon_bytes_int8 < 0.30 * muon_bytes_fp32
    assert muon_bytes_int8 < 0.55 * muon_bytes_bf16
    assert opt_i8.optimizer_state_bytes() < opts["fp32"].optimizer_state_bytes()


def test_int8_muon_retains_fp32_for_small_params_and_handles_unequal_gqa_slices():
    torch.manual_seed(29)
    p_big = nn.Parameter(torch.randn(192, 64))
    p_big._muon_split_sizes = (128, 32, 32)  # unequal GQA slices -> exercises _momentum_update_slices!
    p_small = nn.Parameter(torch.randn(32, 32))  # 1024 < 2048 -> stays FP32!
    p_1d = nn.Parameter(torch.randn(64))

    for batched_ns in (True, False):
        pb_ref = nn.Parameter(p_big.detach().clone())
        pb_ref._muon_split_sizes = (128, 32, 32)
        ps_ref = nn.Parameter(p_small.detach().clone())
        p1_ref = nn.Parameter(p_1d.detach().clone())

        pb_i8 = nn.Parameter(p_big.detach().clone())
        pb_i8._muon_split_sizes = (128, 32, 32)
        ps_i8 = nn.Parameter(p_small.detach().clone())
        p1_i8 = nn.Parameter(p_1d.detach().clone())

        opt_ref = HybridMuonAdamW(
            [
                {"params": [pb_ref, ps_ref], "use_muon": True, "lr": 1e-2, "weight_decay": 0.05},
                {"params": [p1_ref], "use_muon": False, "lr": 1e-3, "weight_decay": 0.0},
            ],
            batched_ns=batched_ns,
            state_dtype="fp32",
        )
        opt_i8 = HybridMuonAdamW(
            [
                {"params": [pb_i8, ps_i8], "use_muon": True, "lr": 1e-2, "weight_decay": 0.05},
                {"params": [p1_i8], "use_muon": False, "lr": 1e-3, "weight_decay": 0.0},
            ],
            batched_ns=batched_ns,
            state_dtype="int8",
        )

        gen = torch.Generator().manual_seed(101)
        for step in range(4):
            gb = torch.randn(pb_ref.shape, generator=gen)
            gs = torch.randn(ps_ref.shape, generator=gen)
            g1 = torch.randn(p1_ref.shape, generator=gen)
            for pb, ps, p1, opt in ((pb_ref, ps_ref, p1_ref, opt_ref), (pb_i8, ps_i8, p1_i8, opt_i8)):
                pb.grad = gb.clone()
                ps.grad = gs.clone()
                p1.grad = g1.clone()
                opt.step()
            if step == 0:
                # Step 1 starts from zero momentum, so update math is bit-identical to FP32!
                assert torch.equal(pb_i8, pb_ref)
                assert torch.equal(ps_i8, ps_ref)
                assert torch.equal(p1_i8, p1_ref)

        assert "momentum_buffer_int8" in opt_i8.state[pb_i8]
        assert opt_i8.state[ps_i8]["momentum_buffer"].dtype == torch.float32
        assert torch.equal(ps_i8, ps_ref)
        assert torch.equal(p1_i8, p1_ref)
        assert (pb_i8 - pb_ref).abs().max().item() < 5e-3


# ---------------------------------------------------------------------------------------------------------------
# 3. Convergence parity on toy 2D+1D problem and tiny Orrery model
# ---------------------------------------------------------------------------------------------------------------


def test_int8_muon_convergence_parity_on_toy_2d_1d_problem():
    torch.manual_seed(42)
    X = torch.randn(256, 64)
    W_true = torch.randn(64, 64) * 0.25
    b_true = torch.randn(64) * 0.1
    Y = F.silu(X @ W_true + b_true)

    losses = {}
    for sdt in ("fp32", "bf16", "int8"):
        torch.manual_seed(99)
        layer = nn.Linear(64, 64, bias=True)
        norm = nn.LayerNorm(64)
        opt = HybridMuonAdamW(
            [
                {"params": [layer.weight], "use_muon": True, "lr": 2e-2, "weight_decay": 0.01},
                {"params": [layer.bias, norm.weight, norm.bias], "use_muon": False, "lr": 5e-3, "weight_decay": 0.0},
            ],
            state_dtype=sdt,
            normuon=True,
        )
        run_losses = []
        for _ in range(35):
            opt.zero_grad(set_to_none=True)
            pred = norm(F.silu(layer(X)))
            tgt = norm(Y).detach()
            loss = F.mse_loss(pred, tgt)
            loss.backward()
            opt.step()
            run_losses.append(float(loss.detach()))
        losses[sdt] = run_losses

    assert losses["int8"][-1] < 0.25 * losses["int8"][0]
    assert abs(losses["int8"][-1] - losses["fp32"][-1]) < 0.02


# ---------------------------------------------------------------------------------------------------------------
# 4. state_dict() / load_state_dict() roundtrips, cross-dtype migration, and SNOO safety
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("normuon", [False, True])
def test_int8_muon_checkpoint_roundtrip_resumes_bit_for_bit(normuon):
    torch.manual_seed(51)
    cfg = _tiny_cfg(hidden_size=128, intermediate_size=256)
    m_a = OrreryForCausalLM(cfg).float()
    opt_a = HybridMuonAdamW.from_model(
        m_a, adam_lr=1e-3, muon_lr=4e-3, normuon=normuon, optim_state_dtype="int8"
    )
    for step in range(3):
        x = torch.randint(3, 120, (2, 16), generator=torch.Generator().manual_seed(800 + step))
        opt_a.zero_grad(set_to_none=True)
        m_a(input_ids=x, labels=x).loss.backward()
        opt_a.step()

    sd = opt_a.state_dict()
    assert sd["optimizer_options"]["state_dtype"] == "int8"
    assert sd["optimizer_options"]["int8_block_size"] == DEFAULT_MUON_INT8_BLOCK_SIZE

    buf = io.BytesIO()
    torch.save({"model": m_a.state_dict(), "opt": sd}, buf)
    buf.seek(0)
    ckpt = torch.load(buf, weights_only=True)

    m_b = OrreryForCausalLM(cfg).float()
    m_b.load_state_dict(ckpt["model"])
    opt_b = HybridMuonAdamW.from_model(
        m_b, adam_lr=1e-3, muon_lr=4e-3, normuon=normuon, optim_state_dtype="int8"
    )
    opt_b.load_state_dict(ckpt["opt"])

    for step in range(3, 6):
        x = torch.randint(3, 120, (2, 16), generator=torch.Generator().manual_seed(800 + step))
        for m, opt in ((m_a, opt_a), (m_b, opt_b)):
            opt.zero_grad(set_to_none=True)
            m(input_ids=x, labels=x).loss.backward()
            opt.step()

    for (name, pa), (_, pb) in zip(m_a.named_parameters(), m_b.named_parameters()):
        assert torch.equal(pa, pb), name


@pytest.mark.parametrize("src, dst", [("fp32", "int8"), ("bf16", "int8"), ("int8", "fp32"), ("int8", "bf16")])
def test_int8_muon_cross_dtype_state_dict_migration(src, dst):
    torch.manual_seed(61)
    cfg = _tiny_cfg(hidden_size=128, intermediate_size=256)
    m_a = OrreryForCausalLM(cfg).float()
    opt_a = HybridMuonAdamW.from_model(m_a, adam_lr=1e-3, muon_lr=4e-3, normuon=True, optim_state_dtype=src)
    x = torch.randint(3, 120, (2, 16), generator=torch.Generator().manual_seed(61))
    opt_a.zero_grad(set_to_none=True)
    m_a(input_ids=x, labels=x).loss.backward()
    opt_a.step()

    sd = copy.deepcopy(opt_a.state_dict())
    m_b = OrreryForCausalLM(cfg).float()
    m_b.load_state_dict(m_a.state_dict())
    opt_b = HybridMuonAdamW.from_model(m_b, adam_lr=1e-3, muon_lr=4e-3, normuon=True, optim_state_dtype=dst)
    opt_b.load_state_dict(sd)

    opt_b.zero_grad(set_to_none=True)
    loss = m_b(input_ids=x, labels=x).loss
    loss.backward()
    opt_b.step()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p).all() for p in m_b.parameters())


def test_snoo_accepts_int8_state_dtype_gracefully():
    torch.manual_seed(71)
    m = OrreryForCausalLM(_tiny_cfg()).float()
    snoo = SNOOOuterOptimizer(m, every=2, outer_lr=0.7, outer_momentum=0.6, state_dtype="int8")
    assert snoo._state_dtype == torch.bfloat16
    assert snoo.step(m) is None
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.01)
    stats = snoo.step(m)
    assert stats is not None and stats["outer_step"] == 1


def test_quantize_blockwise_int8_subnormal_underflow_stays_finite_and_positive_scale():
    # Subnormal amax=1e-44 has amax > 0.0, yet (amax / 127.0) underflows to 0.0 in float32.
    bs = 16
    x = torch.zeros(2 * bs, dtype=torch.float32)
    x[0] = 1e-44
    x[bs] = 2.0
    q, scales = quantize_blockwise_int8(x, block_size=bs)
    assert torch.isfinite(scales).all()
    assert (scales > 0.0).all()
    assert float(scales[0]) == 1.0
    assert torch.equal(q[:bs], torch.zeros(bs, dtype=torch.int8))
    recon = dequantize_blockwise_int8(q, scales, block_size=bs)
    assert torch.isfinite(recon).all()


def test_int8_muon_damp_optimizer_first_moments_and_noncontiguous_install():
    torch.manual_seed(83)
    p_big = nn.Parameter(torch.randn(192, 64))
    p_big._muon_split_sizes = (128, 32, 32)
    p_1d = nn.Parameter(torch.randn(64))
    opt = HybridMuonAdamW(
        [
            {"params": [p_big], "use_muon": True, "lr": 1e-2, "weight_decay": 0.0},
            {"params": [p_1d], "use_muon": False, "lr": 1e-3, "weight_decay": 0.0},
        ],
        normuon=True,
        samuon_rho=0.1,
        state_dtype="int8",
        int8_block_size=2048,
    )
    p_big.grad = torch.randn_like(p_big)
    p_1d.grad = torch.randn_like(p_1d)
    opt.step()

    st_big = opt.state[p_big]
    st_1d = opt.state[p_1d]
    nv_before = st_big["normuon_v"].clone()
    sv_before = st_big["samuon_v"].clone()
    v2_before = st_1d["exp_avg_sq"].clone()
    exp_before = st_1d["exp_avg"].clone()
    recon_before = dequantize_blockwise_int8(
        st_big["momentum_buffer_int8"], st_big["momentum_buffer_scales"], 2048
    )

    # Partial damping (0 < f < 1): scales INT8 momentum blocks and exp_avg while leaving second moments/aux intact.
    damped = damp_optimizer_first_moments(opt, 0.5)
    assert damped == 2
    recon_after = dequantize_blockwise_int8(
        st_big["momentum_buffer_int8"], st_big["momentum_buffer_scales"], 2048
    )
    assert torch.allclose(recon_after, recon_before * 0.5, atol=1e-6)
    assert torch.allclose(st_1d["exp_avg"], exp_before * 0.5, atol=1e-6)
    assert torch.equal(st_big["normuon_v"], nv_before)
    assert torch.equal(st_big["samuon_v"], sv_before)
    assert torch.equal(st_1d["exp_avg_sq"], v2_before)

    # Scale underflow guard during 0 < f < 1: tiny scale that underflows to 0 zeroes its block and restores scale=1.0.
    st_big["momentum_buffer_scales"][0] = 1e-45
    st_big["momentum_buffer_int8"].reshape(-1)[0] = 42
    damp_optimizer_first_moments(opt, 0.5)
    assert float(st_big["momentum_buffer_scales"][0]) == 1.0
    assert torch.equal(
        st_big["momentum_buffer_int8"].reshape(-1)[:2048],
        torch.zeros(2048, dtype=torch.int8),
    )

    # Non-contiguous state tensors loaded via load_state_dict are installed contiguous so slice updates apply cleanly.
    sd = copy.deepcopy(opt.state_dict())
    for k, v in sd["state"].items():
        if "momentum_buffer_int8" in v:
            v["momentum_buffer_int8"] = v["momentum_buffer_int8"].t().contiguous().t()
            assert not v["momentum_buffer_int8"].is_contiguous()
    opt.load_state_dict(sd)
    st_big = opt.state[p_big]
    st_1d = opt.state[p_1d]
    assert st_big["momentum_buffer_int8"].is_contiguous()
    p_big.grad = torch.randn_like(p_big)
    p_1d.grad = torch.randn_like(p_1d)
    opt.step()
    assert st_big["momentum_buffer_int8"].abs().sum().item() > 0

    # Zero damping (f == 0.0): zeroes INT8 buffer and resets all scales to 1.0.
    v2_before_zero = st_1d["exp_avg_sq"].clone()
    assert damp_optimizer_first_moments(opt, 0.0) == 2
    assert torch.equal(st_big["momentum_buffer_int8"], torch.zeros_like(st_big["momentum_buffer_int8"]))
    assert torch.equal(st_big["momentum_buffer_scales"], torch.ones_like(st_big["momentum_buffer_scales"]))
    assert torch.equal(st_1d["exp_avg"], torch.zeros_like(st_1d["exp_avg"]))
    assert torch.equal(st_1d["exp_avg_sq"], v2_before_zero)
