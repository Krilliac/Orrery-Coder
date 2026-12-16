"""Targeted unit and parity tests for AMD Radeon RX 9060 XT (gfx1200 / RDNA 4) ROCm training optimizations.

Runnable under pytest (`pytest orrery-zero/benchmarks/amd_train_tests.py`) or standalone
(`python orrery-zero/benchmarks/amd_train_tests.py`) so ROCm venvs without pytest can run the full suite.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import traceback

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from orrery.fused_rocm_ops import (
    chunked_linear_cross_entropy,
    configure_rocm_tunableop,
    rocm_fused_ops_available,
    rocm_qknorm_rope_qkv_packed,
    rocm_sr_bf16_muon_update_,
)
from orrery.lowprec_training import (
    OCP_FP8_WEIGHT_CACHE_MODES,
    OrreryFP8Linear,
    bump_ocp_fp8_weight_generation,
    can_use_rocm_fp8_fused_swiglu,
    convert_to_ocp_fp8_linear,
    is_rocm_rdna4_device,
    ocp_fp8_fused_swiglu_ffn,
    refresh_ocp_fp8_weight_scales,
    resolve_ocp_fp8_recipe,
    set_ocp_fp8_enabled,
)
from orrery.modeling_orrery import (
    OrreryConfig,
    OrreryForCausalLM,
    _consume_precomputed_rocm_varlen_meta,
    build_varlen_cu_seqlens_from_ids,
    set_precomputed_rocm_varlen_meta,
)
from orrery.muon import (
    ALL_NS_MODES,
    HybridMuonAdamW,
    dequantize_blockwise_int8,
    newton_schulz_turbo4,
    newton_schulz_turbo4_fp8,
    quantize_blockwise_int8,
)
from orrery.train_lm import _validate_run_args, build_arg_parser

_IS_HIP = getattr(torch.version, "hip", None) is not None
_HAS_HIP = _IS_HIP and torch.cuda.is_available()
_HAS_RDNA4 = _HAS_HIP and is_rocm_rdna4_device(torch.device("cuda"))
_HAS_HIP_KERNELS = _HAS_HIP and rocm_fused_ops_available()


def _skip_if(cond: bool, reason: str) -> bool:
    if not cond:
        return False
    try:
        import pytest

        pytest.skip(reason)
    except ImportError:
        return True
    return True


def test_cli_flags_and_validation() -> None:
    assert "turbo4_fp8" in ALL_NS_MODES
    assert OCP_FP8_WEIGHT_CACHE_MODES == ("both", "bwd", "fwd")
    parser = build_arg_parser()

    for mode in ("both", "bwd", "fwd"):
        args = parser.parse_args(
            [
                "--ocp-fp8-linear",
                "--ocp-fp8-recipe",
                "tensorwise",
                "--ocp-fp8-cache-weights",
                "--ocp-fp8-cache-weights-mode",
                mode,
                "--ocp-fp8-cache-weights-mib",
                "512",
                "--muon-ns-mode",
                "turbo4_fp8",
                "--no-batched-ns",
            ]
        )
        _validate_run_args(args)
        assert args.ocp_fp8_cache_weights is True
        assert args.ocp_fp8_cache_weights_mode == mode
        assert args.muon_ns_mode == "turbo4_fp8"
        assert args.no_batched_ns is True

    # rowwise must still reject --ocp-fp8-cache-weights
    bad = parser.parse_args(["--ocp-fp8-linear", "--ocp-fp8-recipe", "rowwise", "--ocp-fp8-cache-weights"])
    raised = False
    try:
        _validate_run_args(bad)
    except ValueError:
        raised = True
    assert raised, "rowwise + --ocp-fp8-cache-weights must raise ValueError"


def test_configure_rocm_tunableop_and_mixed_fp8_filter() -> None:
    with tempfile.TemporaryDirectory() as td:
        csv_path = Path(td) / "test_tunable.csv"
        csv_path.write_text(
            "\n".join(
                [
                    "Validator,PT_VERSION,2.14.0",
                    "Validator,GCN_ARCH_NAME,gfx1200",
                    "ScaledGemmTunableOp_Float8_e4m3fn_Float8_e4m3fn_BFloat16_TN,tn_2048_2048_2048_ld_2048_2048_2048_rw_0_bias_None,Gemm_Hipblaslt_60782,0.116",
                    "ScaledGemmTunableOp_Float8_e5m2_Float8_e4m3fn_BFloat16_TN,tn_2048_4096_2048_ld_2048_2048_2048_rw_0_bias_None,Gemm_Hipblaslt_21351,0.225",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        env: dict[str, str] = {}
        updates = configure_rocm_tunableop(csv_path, tuning=False, environ=env)
        assert updates["PYTORCH_TUNABLEOP_ENABLED"] == "1"
        assert updates["PYTORCH_TUNABLEOP_TUNING"] == "0"
        assert updates["PYTORCH_TUNABLEOP_FILENAME"] == str(csv_path)
        assert env["TORCH_BLAS_PREFER_HIPBLASLT"] == "1"

        if _HAS_RDNA4:
            # Verify live loader loads curated repo CSV cleanly with >0 entries and filters mixed-FP8 rows.
            repo_csv = REPO_ROOT / "orrery-zero/benchmarks/amd_train_tunableop_gfx1200.csv"
            if repo_csv.is_file():
                live = configure_rocm_tunableop(repo_csv, tuning=False)
                assert int(live.get("TUNABLEOP_LOADED_ENTRIES", "0")) >= 10
                # Confirm curated CSV has zero mixed e5m2/e4m3fn rows
                txt = repo_csv.read_text(encoding="utf-8")
                assert "ScaledGemmTunableOp_Float8_e5m2_Float8_e4m3fn_" not in txt
                assert "ScaledGemmTunableOp_Float8_e4m3fn_Float8_e5m2_" not in txt
            # Confirm defensive filter strips mixed-FP8 row on live read
            old_env = os.environ.get("ORRERY_ALLOW_ROCM_MIXED_FP8_TUNABLEOP")
            os.environ.pop("ORRERY_ALLOW_ROCM_MIXED_FP8_TUNABLEOP", None)
            try:
                configure_rocm_tunableop(csv_path, tuning=False)
                results = torch.cuda.tunable.get_results()
                for item in results:
                    assert "Float8_e5m2_Float8_e4m3fn" not in str(item)
            finally:
                if old_env is not None:
                    os.environ["ORRERY_ALLOW_ROCM_MIXED_FP8_TUNABLEOP"] = old_env
                torch.cuda.tunable.enable(False)


def test_resolve_ocp_fp8_recipe_rdna4() -> None:
    if _skip_if(not _HAS_RDNA4, "requires RDNA 4 ROCm GPU"):
        return
    rec, note = resolve_ocp_fp8_recipe("rowwise", torch.device("cuda"))
    assert rec == "tensorwise"
    assert note is not None and "tensorwise" in note
    rec_ov, note_ov = resolve_ocp_fp8_recipe("rowwise", torch.device("cuda"), allow_rocm_rowwise=True)
    assert rec_ov == "rowwise" and note_ov is None
    rec_tw, note_tw = resolve_ocp_fp8_recipe("tensorwise", torch.device("cuda"))
    assert rec_tw == "tensorwise" and note_tw is None


def test_build_varlen_cu_seqlens_cpu_parity() -> None:
    bos = 1
    rng = np.random.default_rng(1234)
    for case_name, arr in [
        ("no_bos", np.full((2, 16), 7, dtype=np.int64)),
        ("all_bos", np.full((2, 8), bos, dtype=np.int64)),
        ("leading_and_mid_bos", np.array([[1, 5, 6, 1, 8, 9, 10, 1], [3, 4, 1, 2, 1, 1, 9, 8]], dtype=np.int64)),
        ("random_packed", np.where(rng.random((4, 64)) < 0.12, bos, rng.integers(2, 100, size=(4, 64)))),
    ]:
        cu_cpu, max_cpu = build_varlen_cu_seqlens_from_ids(arr, bos)
        # Reference exact calculation
        B, T = arr.shape
        expected_starts = []
        for b in range(B):
            row = arr[b]
            expected_starts.append(b * T)
            for t in range(1, T):
                if row[t] == bos:
                    expected_starts.append(b * T + t)
        expected_starts.append(B * T)
        exp = torch.tensor(expected_starts, dtype=torch.int32)
        exp_max = int((exp[1:] - exp[:-1]).max().item())
        assert torch.equal(cu_cpu, exp), f"{case_name}: cu mismatch {cu_cpu.tolist()} vs {exp.tolist()}"
        assert max_cpu == exp_max, f"{case_name}: max_len mismatch {max_cpu} vs {exp_max}"

    # Verify one-shot consume and mismatch rejection
    cu = torch.tensor([0, 4, 8], dtype=torch.int32)
    ids_a = torch.zeros((2, 4), dtype=torch.long)
    ids_b = torch.zeros((2, 4), dtype=torch.long)
    set_precomputed_rocm_varlen_meta(ids_a, cu, 4)
    assert _consume_precomputed_rocm_varlen_meta(ids_b) is None
    got = _consume_precomputed_rocm_varlen_meta(ids_a)
    assert got is not None and got[1] == 4 and torch.equal(got[0], cu)
    assert _consume_precomputed_rocm_varlen_meta(ids_a) is None


def test_tensorwise_fp8_weight_cache_budget_and_parity() -> None:
    # CPU budget selection + decay release
    class ToyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.small_proj = nn.Linear(512, 512, bias=False)
            self.big_proj = nn.Linear(1024, 2048, bias=False)
            self.med_proj = nn.Linear(1024, 1024, bias=False)
            self.lm_head = nn.Linear(1024, 2048, bias=False)

    net = ToyNet()
    # mode="both" costs 2 B/elem: big=4 MiB, med=2 MiB, small=0.5 MiB -> cap 4.6 MiB picks big + small
    n_conv = convert_to_ocp_fp8_linear(
        net,
        recipe="tensorwise",
        cache_weight_scales=True,
        cache_fp8_weights=True,
        cache_weights_mode="both",
        cache_fp8_weights_max_bytes=int(4.6 * 1024 * 1024),
    )
    assert n_conv == 3
    assert isinstance(net.big_proj, OrreryFP8Linear) and net.big_proj.cache_fp8_weights is True
    assert isinstance(net.small_proj, OrreryFP8Linear) and net.small_proj.cache_fp8_weights is True
    assert isinstance(net.med_proj, OrreryFP8Linear) and net.med_proj.cache_fp8_weights is False

    if not _HAS_RDNA4:
        return

    dev = torch.device("cuda")
    torch.manual_seed(0)
    for mode in ("both", "bwd", "fwd"):
        w = torch.randn(512, 256, device=dev, dtype=torch.bfloat16) * 0.05
        x = torch.randn(2, 64, 256, device=dev, dtype=torch.bfloat16) * 0.2
        dy = torch.randn(2, 64, 512, device=dev, dtype=torch.bfloat16) * 0.1

        ref_lin = nn.Linear(256, 512, bias=False, device=dev, dtype=torch.bfloat16)
        ref_lin.weight.data.copy_(w)
        ref_fp8 = OrreryFP8Linear.from_linear(ref_lin, recipe="tensorwise", cache_weight_scales=True, cache_fp8_weights=False)

        cas_lin = nn.Linear(256, 512, bias=False, device=dev, dtype=torch.bfloat16)
        cas_lin.weight.data.copy_(w)
        cas_fp8 = OrreryFP8Linear.from_linear(
            cas_lin, recipe="tensorwise", cache_weight_scales=True, cache_fp8_weights=True, cache_weights_mode=mode
        )
        refresh_ocp_fp8_weight_scales(cas_fp8)

        x1 = x.clone().requires_grad_(True)
        y1 = ref_fp8(x1)
        y1.backward(dy)

        x2 = x.clone().requires_grad_(True)
        y2 = cas_fp8(x2)
        y2.backward(dy)

        assert torch.allclose(y1, y2, atol=1e-2, rtol=1e-2), f"mode={mode} fwd mismatch"
        assert torch.allclose(x1.grad, x2.grad, atol=1e-2, rtol=1e-2), f"mode={mode} dx mismatch"
        assert torch.allclose(ref_fp8.weight.grad, cas_fp8.weight.grad, atol=2e-2, rtol=2e-2), f"mode={mode} dw mismatch"

        # Mutate weight + bump generation -> cache must refresh and match updated weight
        with torch.no_grad():
            delta = torch.randn_like(w) * 0.1
            ref_fp8.weight.add_(delta)
            cas_fp8.weight.add_(delta)
        bump_ocp_fp8_weight_generation(ref_fp8)
        bump_ocp_fp8_weight_generation(cas_fp8)
        refresh_ocp_fp8_weight_scales(ref_fp8)
        refresh_ocp_fp8_weight_scales(cas_fp8)
        assert torch.allclose(ref_fp8(x), cas_fp8(x), atol=1e-2, rtol=1e-2), f"mode={mode} post-refresh mismatch"

        # Decay to BF16 must free cached buffers
        set_ocp_fp8_enabled(cas_fp8, False)
        assert cas_fp8._buffers.get("_fp8_wq_buf") is None
        assert cas_fp8._buffers.get("_fp8_wtq_buf") is None


def test_hip_fp8_swiglu_qknorm_sr_kernels_parity() -> None:
    if _skip_if(not (_HAS_RDNA4 and _HAS_HIP_KERNELS), "requires RDNA 4 ROCm GPU with HIP kernels"):
        return
    dev = torch.device("cuda")
    torch.manual_seed(11)

    # 1. FP8 e4m3 quant + transpose + e5m2 dual
    x = torch.randn(256, 512, device=dev, dtype=torch.bfloat16) * 0.3
    xq, sx = torch.ops.orrery.rocm_fp8_quantize_e4m3(x)
    amax = x.float().abs().amax().clamp(min=1e-12)
    ref_s = amax / 448.0
    ref_q = (x.float() * (448.0 / amax)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    assert torch.allclose(sx, ref_s, rtol=1e-5, atol=1e-7)
    assert torch.allclose(xq.float(), ref_q.float(), atol=1e-2, rtol=1e-2)

    xtq = torch.ops.orrery.rocm_fp8_transpose_u8(xq)
    assert torch.equal(xtq.view(torch.uint8), xq.view(torch.uint8).t().contiguous())

    dyq, dytq, sdy = torch.ops.orrery.rocm_fp8_quantize_e5m2_dual(x)
    assert torch.equal(dytq.view(torch.uint8), dyq.view(torch.uint8).t().contiguous())
    assert torch.allclose(sdy, amax / 57344.0, rtol=1e-5, atol=1e-7)

    # 2. Fused OCP FP8 SwiGLU FFN vs unfused FP8 linear + SwiGLU
    gu_w = torch.randn(512, 256, device=dev, dtype=torch.bfloat16) * 0.04
    dn_w = torch.randn(256, 256, device=dev, dtype=torch.bfloat16) * 0.04
    gu_lin = OrreryFP8Linear.from_linear(
        nn.Linear(256, 512, bias=False, device=dev, dtype=torch.bfloat16),
        recipe="tensorwise",
        cache_weight_scales=True,
        cache_fp8_weights=True,
        cache_weights_mode="both",
    )
    dn_lin = OrreryFP8Linear.from_linear(
        nn.Linear(256, 256, bias=False, device=dev, dtype=torch.bfloat16),
        recipe="tensorwise",
        cache_weight_scales=True,
        cache_fp8_weights=True,
        cache_weights_mode="both",
    )
    gu_lin.weight.data.copy_(gu_w)
    dn_lin.weight.data.copy_(dn_w)
    refresh_ocp_fp8_weight_scales(gu_lin)
    refresh_ocp_fp8_weight_scales(dn_lin)

    inp = torch.randn(2, 64, 256, device=dev, dtype=torch.bfloat16) * 0.2
    dout = torch.randn(2, 64, 256, device=dev, dtype=torch.bfloat16) * 0.1
    assert can_use_rocm_fp8_fused_swiglu(inp, gu_lin, dn_lin)

    inp_f = inp.clone().requires_grad_(True)
    y_f = ocp_fp8_fused_swiglu_ffn(inp_f, gu_lin, dn_lin)
    y_f.backward(dout)
    g_gu_f = gu_lin.weight.grad.clone()
    g_dn_f = dn_lin.weight.grad.clone()
    gu_lin.weight.grad = None
    dn_lin.weight.grad = None

    inp_u = inp.clone().requires_grad_(True)
    g, u = gu_lin(inp_u).chunk(2, dim=-1)
    y_u = dn_lin(F.silu(g) * u)
    y_u.backward(dout)
    assert torch.allclose(y_f, y_u, atol=2e-2, rtol=2e-2)
    assert torch.allclose(inp_f.grad, inp_u.grad, atol=3e-2, rtol=3e-2)
    assert torch.allclose(g_gu_f, gu_lin.weight.grad, atol=3e-2, rtol=3e-2)
    assert torch.allclose(g_dn_f, dn_lin.weight.grad, atol=3e-2, rtol=3e-2)

    # 3. Fused QK-RMSNorm + RoPE + packed QKV (D=128) vs reference
    B, T, Hq, Hkv, D = 2, 32, 8, 2, 128
    qkv = torch.randn(B, T, (Hq + 2 * Hkv) * D, device=dev, dtype=torch.bfloat16, requires_grad=True)
    qw = torch.ones(D, device=dev, dtype=torch.float32, requires_grad=True)
    kw = torch.ones(D, device=dev, dtype=torch.float32, requires_grad=True)
    theta = torch.randn(1, T, D, device=dev, dtype=torch.float32)
    cos = torch.cos(theta)
    sin = torch.sin(theta)
    qp, kp, vp = rocm_qknorm_rope_qkv_packed(qkv, qw, kw, cos, sin, Hq, Hkv, eps=1e-6)
    dq = torch.randn_like(qp)
    dk = torch.randn_like(kp)
    dv = torch.randn_like(vp)
    (qp * dq).sum().add((kp * dk).sum()).add((vp * dv).sum()).backward()
    gqkv_hip, gqw_hip, gkw_hip = qkv.grad.clone(), qw.grad.clone(), kw.grad.clone()

    qkv_r = qkv.detach().clone().requires_grad_(True)
    qw_r = qw.detach().clone().requires_grad_(True)
    kw_r = kw.detach().clone().requires_grad_(True)
    qf, kf, vf = qkv_r.split((Hq * D, Hkv * D, Hkv * D), dim=-1)
    qf = qf.view(B, T, Hq, D)
    kf = kf.view(B, T, Hkv, D)
    vf = vf.view(B, T, Hkv, D)

    def _rms(t: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        inv = torch.rsqrt(t.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return (t.float() * inv).to(t.dtype) * w.to(t.dtype)

    def _rope(t: torch.Tensor) -> torch.Tensor:
        t32 = t.float()
        x1, x2 = t32[..., : D // 2], t32[..., D // 2 :]
        c = cos.unsqueeze(2)
        s = sin.unsqueeze(2)
        r1 = x1 * c[..., : D // 2] - x2 * s[..., : D // 2]
        r2 = x2 * c[..., D // 2 :] + x1 * s[..., D // 2 :]
        return torch.cat([r1, r2], dim=-1).to(t.dtype)

    qr = _rope(_rms(qf, qw_r)).reshape(B * T, Hq, D)
    kr = _rope(_rms(kf, kw_r)).reshape(B * T, Hkv, D)
    vr = vf.reshape(B * T, Hkv, D)
    (qr * dq).sum().add((kr * dk).sum()).add((vr * dv).sum()).backward()
    assert torch.allclose(qp, qr, atol=2e-2, rtol=2e-2)
    assert torch.allclose(kp, kr, atol=2e-2, rtol=2e-2)
    assert torch.equal(vp, vr)
    assert torch.allclose(gqkv_hip, qkv_r.grad, atol=3e-2, rtol=3e-2)
    assert torch.allclose(gqw_hip, qw_r.grad, atol=1e-1, rtol=2e-2)
    assert torch.allclose(gkw_hip, kw_r.grad, atol=1e-1, rtol=2e-2)

    # 4. HIP SR-BF16 Muon update unbiasedness check (zero bias across repeated small updates)
    p0 = torch.ones(4096, device=dev, dtype=torch.bfloat16)
    upd = torch.full((4096,), -1e-4, device=dev, dtype=torch.bfloat16)
    gen = torch.Generator(device=dev).manual_seed(99)
    p = p0.clone()
    for _ in range(200):
        ok = rocm_sr_bf16_muon_update_(p, upd, lr_wd=0.0, neg_lr_scale=1.0, cautious_wd=False, generator=gen)
        assert ok is True
    # Expected mean after 200 * (-1e-4) = -0.02 -> 0.98 (deterministic RTNE would stall at 1.0!)
    mean_val = float(p.float().mean().item())
    assert abs(mean_val - 0.98) < 0.005, f"SR-BF16 mean drifted: {mean_val}"


def test_chunked_ce_c512_and_c1024_unaligned_tail_parity() -> None:
    if _skip_if(not _HAS_HIP, "requires ROCm GPU"):
        return
    dev = torch.device("cuda")
    torch.manual_seed(21)
    # 1022 rows exercises _pad_ce_tail_chunk for both C=512 (tail 510->512) and C=1024 (tail 1022->1024)
    N, D, V = 1022, 128, 2048
    h0 = torch.randn(N, D, device=dev, dtype=torch.bfloat16) * 0.2
    w0 = torch.randn(V, D, device=dev, dtype=torch.bfloat16) * 0.05
    y = torch.randint(0, V, (N,), device=dev, dtype=torch.long)
    y[::17] = -100

    h_ref = h0.float().clone().requires_grad_(True)
    w_ref = w0.float().clone().requires_grad_(True)
    loss_ref = F.cross_entropy(h_ref @ w_ref.t(), y, ignore_index=-100)
    loss_ref.backward()

    for cs in (512, 1024):
        h = h0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        loss = chunked_linear_cross_entropy(h, w, y, chunk_size=cs)
        loss.backward()
        assert torch.allclose(loss.float(), loss_ref.detach(), atol=5e-3, rtol=5e-3), f"C={cs} loss mismatch"
        assert torch.allclose(h.grad.float(), h_ref.grad, atol=3e-2, rtol=3e-2), f"C={cs} grad_h mismatch"
        assert torch.allclose(w.grad.float(), w_ref.grad, atol=3e-2, rtol=3e-2), f"C={cs} grad_w mismatch"


def test_rocm_triton_int8_momentum_and_slices_parity() -> None:
    if _skip_if(not _HAS_HIP, "requires ROCm GPU"):
        return
    dev = torch.device("cuda")
    torch.manual_seed(33)
    # Test both whole param (o_proj) and fused sliced param (qkv_proj with unequal splits)
    p_whole = nn.Parameter(torch.randn(512, 512, device=dev, dtype=torch.bfloat16) * 0.02)
    p_fused = nn.Parameter(torch.randn(768, 512, device=dev, dtype=torch.bfloat16) * 0.02)
    p_fused._muon_split_sizes = (512, 128, 128)
    g_whole = torch.randn_like(p_whole) * 0.01
    g_fused = torch.randn_like(p_fused) * 0.01

    opt = HybridMuonAdamW(
        [{"params": [p_whole, p_fused], "use_muon": True, "lr": 1e-3, "weight_decay": 0.01}],
        state_dtype="int8",
        sr_weights=True,
        ns_mode="turbo4_fp8",
        batched_ns=False,
    )
    for _ in range(3):
        p_whole.grad = g_whole.clone()
        p_fused.grad = g_fused.clone()
        opt.step()
    assert torch.isfinite(p_whole).all() and torch.isfinite(p_fused).all()
    assert opt.state[p_fused]["momentum_buffer_int8"].dtype == torch.int8
    # Spot-check dequantized int8 momentum matches manual step direction
    b_deq = dequantize_blockwise_int8(
        opt.state[p_whole]["momentum_buffer_int8"],
        opt.state[p_whole]["momentum_buffer_scales"],
        opt.int8_block_size,
    )
    cos = F.cosine_similarity(b_deq.flatten(), g_whole.float().flatten(), dim=0).item()
    assert cos > 0.99, f"INT8 momentum cosine too low: {cos}"


def test_turbo4_fp8_ns_accuracy_and_fallback() -> None:
    # CPU fallback must run cleanly
    G_cpu = torch.randn(32, 64, dtype=torch.float32)
    O_cpu = newton_schulz_turbo4_fp8(G_cpu, steps=4)
    assert O_cpu.shape == G_cpu.shape and torch.isfinite(O_cpu).all()

    if not _HAS_RDNA4:
        return
    dev = torch.device("cuda")
    for shape in [(2048, 2048), (2048, 5632), (5632, 2048), (512, 2048)]:
        torch.manual_seed(7)
        G = torch.randn(shape, device=dev, dtype=torch.bfloat16)
        U, _, Vh = torch.linalg.svd(G.float(), full_matrices=False)
        exact = U @ Vh
        o_bf16 = newton_schulz_turbo4(G, steps=4).float()
        o_fp8 = newton_schulz_turbo4_fp8(G, steps=4).float()
        assert torch.isfinite(o_fp8).all(), f"nonfinite output for {shape}"
        cos_exact = F.cosine_similarity(o_fp8.flatten(), exact.flatten(), dim=0).item()
        cos_pair = F.cosine_similarity(o_fp8.flatten(), o_bf16.flatten(), dim=0).item()
        assert cos_exact >= 0.975, f"{shape}: cos(fp8, exact)={cos_exact:.4f} < 0.975"
        assert cos_pair >= 0.990, f"{shape}: cos(fp8, bf16)={cos_pair:.4f} < 0.990"


def test_compiled_block_fp8_varlen_zero_graph_breaks() -> None:
    if _skip_if(not (_HAS_RDNA4 and _HAS_HIP_KERNELS), "requires RDNA 4 ROCm GPU with HIP kernels"):
        return
    dev = torch.device("cuda")
    torch.manual_seed(42)
    cfg = OrreryConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        num_prelude_layers=1,
        num_trunk_layers=1,
        num_coda_layers=0,
        prelude_layer_types=("gqa",),
        trunk_layer_types=("gqa",),
        coda_layer_types=(),
        trunk_recursions=1,
        intra_doc_mask=True,
        intra_doc_backend="flex",
        bos_token_id=1,
    )
    model = OrreryForCausalLM(cfg).to(device=dev, dtype=torch.bfloat16)
    model.fuse_projections()
    convert_to_ocp_fp8_linear(
        model,
        recipe="tensorwise",
        cache_weight_scales=True,
        cache_fp8_weights=True,
        cache_weights_mode="both",
    )
    refresh_ocp_fp8_weight_scales(model)
    model.model.prelude[0] = torch.compile(model.model.prelude[0], fullgraph=True, dynamic=False)
    model.model.trunk[0] = torch.compile(model.model.trunk[0], fullgraph=True, dynamic=False)

    ids_np = np.random.default_rng(0).integers(2, 250, size=(2, 64), dtype=np.int64)
    ids_np[:, 0] = 1
    ids_np[0, 32] = 1
    input_ids = torch.from_numpy(ids_np).to(dev)
    cu_cpu, max_len = build_varlen_cu_seqlens_from_ids(ids_np, 1)
    set_precomputed_rocm_varlen_meta(input_ids, cu_cpu.to(dev), max_len)

    out = model(input_ids=input_ids, labels=input_ids)
    assert out.loss is not None and torch.isfinite(out.loss).all()
    out.loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"nonfinite grad in {name}"


def main() -> int:
    tests = [
        test_cli_flags_and_validation,
        test_configure_rocm_tunableop_and_mixed_fp8_filter,
        test_resolve_ocp_fp8_recipe_rdna4,
        test_build_varlen_cu_seqlens_cpu_parity,
        test_tensorwise_fp8_weight_cache_budget_and_parity,
        test_hip_fp8_swiglu_qknorm_sr_kernels_parity,
        test_chunked_ce_c512_and_c1024_unaligned_tail_parity,
        test_rocm_triton_int8_momentum_and_slices_parity,
        test_turbo4_fp8_ns_accuracy_and_fallback,
        test_compiled_block_fp8_varlen_zero_graph_breaks,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"[PASS] {fn.__name__}", flush=True)
        except Exception as exc:
            if type(exc).__name__ == "Skipped":
                print(f"[SKIP] {fn.__name__}: {exc}", flush=True)
                continue
            failed += 1
            print(f"[FAIL] {fn.__name__}: {exc}", flush=True)
            traceback.print_exc()
    print(f"\nSummary: {len(tests) - failed}/{len(tests)} passed, {failed} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
