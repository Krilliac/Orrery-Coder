"""Tests for Tier-A Fast Muon NS (Gram-NS / symmul / Turbo-NS4), fused NorMuon, and K=1 SNOO outer Nesterov.

Covers:
  - Gram-NS vs standard NS5 numerical equivalence (single & batched, fp32 & bf16, default & polar_express)
  - Analytical FLOP reduction (>= 40% on zero-core-1b-gqa with SYRK) + runtime rectangular matmul count (-80%)
  - Turbo-NS4 (AOL-preconditioned 4-step NS) orthogonalisation accuracy, finite safety, and 4-step dispatch
  - Fused NorMuon 2-pass parity against reference ``normuon_normalize_`` (fp32, bf16, extreme scales, split_dim0)
  - SNOO K=1 outer Nesterov mathematical parity against PyTorch SGD(nesterov=True) + mid-round checkpoint/resume
  - 0 ULP bitwise parity on all default paths + CLI validation + legacy checkpoint resume hygiene
"""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.checkpointing as checkpointing  # noqa: E402
import orrery.muon as muon_mod  # noqa: E402
from orrery import train_lm  # noqa: E402
from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.export_gguf import check_exportable_config  # noqa: E402
from orrery.modeling_orrery import OrreryForCausalLM  # noqa: E402
from orrery.muon import (  # noqa: E402
    NS_MODES,
    HybridMuonAdamW,
    SNOOOuterOptimizer,
    newton_schulz_5,
    newton_schulz_5_batched,
    newton_schulz_flops,
    newton_schulz_gram,
    newton_schulz_gram_batched,
    newton_schulz_turbo4,
    newton_schulz_turbo4_batched,
    normuon_normalize_,
    normuon_normalize_fused_,
    symmul,
    symmul_batched,
)
from orrery.tests.test_training_fixes import _load_state, run_env  # noqa: E402, F401


def _spectrum_matrix(rows: int, cols: int, lo: float, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    k = min(rows, cols)
    u, _ = torch.linalg.qr(torch.randn(rows, k, generator=g, dtype=torch.float64))
    v, _ = torch.linalg.qr(torch.randn(cols, k, generator=g, dtype=torch.float64))
    s = torch.logspace(math.log10(lo), 0.0, k, dtype=torch.float64)
    return ((u * s) @ v.T).float()


def _tiny_model(seed: int = 0, *, tie_word_embeddings: bool = True) -> OrreryForCausalLM:
    torch.manual_seed(seed)
    cfg = OrreryConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=176,  # exact 2.75x FFN aspect ratio like zero-core-1b-gqa (2048 x 5632)
        num_prelude_layers=0,
        num_trunk_layers=2,
        num_coda_layers=0,
        num_attention_heads=4,
        num_key_value_heads=2,
        use_loop_cond=False,
        logit_softcap=0.0,
        max_position_embeddings=64,
        tie_word_embeddings=tie_word_embeddings,
        use_chunked_ce=False,
    )
    return OrreryForCausalLM(cfg).float()


# --------------------------------------------------------------------------------------------------------------
# 1. Gram-NS vs Standard NS5 accuracy + FLOP & matmul reduction
# --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("shape", [(64, 176), (176, 64), (32, 128), (128, 32), (64, 64)])
@pytest.mark.parametrize("coeffs", ["default", "polar_express"])
@pytest.mark.parametrize("force_gram", [False, True])
def test_gram_ns_matches_standard_ns5_single_and_batched(shape, coeffs, force_gram):
    g = torch.Generator().manual_seed(101)
    mats = torch.randn(3, *shape, generator=g)
    for i in range(3):
        ref = newton_schulz_5(mats[i], steps=5, coeffs=coeffs)
        got = newton_schulz_gram(mats[i], steps=5, coeffs=coeffs, force_gram=force_gram)
        assert got.shape == ref.shape and got.dtype == ref.dtype
        assert torch.isfinite(got).all()
        assert (ref - got).abs().max().item() < 5e-5, (shape, coeffs, force_gram)

    ref_b = newton_schulz_5_batched(mats, steps=5, coeffs=coeffs)
    got_b = newton_schulz_gram_batched(mats, steps=5, coeffs=coeffs, force_gram=force_gram)
    assert got_b.shape == ref_b.shape and got_b.dtype == ref_b.dtype
    assert torch.isfinite(got_b).all()
    assert (ref_b - got_b).abs().max().item() < 5e-5
    # Mode dispatch on newton_schulz_5 / newton_schulz_5_batched agrees identically
    if not force_gram:
        assert torch.equal(got, newton_schulz_5(mats[2], steps=5, coeffs=coeffs, mode="gram"))
        assert torch.equal(got_b, newton_schulz_5_batched(mats, steps=5, coeffs=coeffs, mode="gram"))


@pytest.mark.parametrize("coeffs", ["default", "polar_express"])
def test_gram_ns_stable_on_ill_conditioned_spectra_fp32_and_bf16(coeffs):
    m = _spectrum_matrix(64, 176, lo=2e-3, seed=7)
    ref = newton_schulz_5(m, steps=5, coeffs=coeffs)
    got_fp32 = newton_schulz_gram(m, steps=5, coeffs=coeffs)
    assert torch.isfinite(got_fp32).all()
    assert (ref - got_fp32).abs().max().item() < 2e-4

    # BF16 input: fp32 Gram recurrence must stay completely finite and accurate (no bf16 cancellation blowup)
    got_bf16 = newton_schulz_gram(m.to(torch.bfloat16), steps=5, coeffs=coeffs)
    assert got_bf16.dtype == torch.bfloat16 and torch.isfinite(got_bf16.float()).all()
    sv_err_ref = (torch.linalg.svdvals(ref.double()) - 1.0).abs().mean().item()
    sv_err_bf16 = (torch.linalg.svdvals(got_bf16.double()) - 1.0).abs().mean().item()
    assert sv_err_bf16 < sv_err_ref + 0.03, (sv_err_bf16, sv_err_ref)


def test_gram_ns_flops_reduction_on_zero_core_1b_gqa():
    # zero-core-1b-gqa Muon 2D matrices (20 layers):
    #   60 FFN (2048x5632), 40 Q/O (2048x2048), 40 KV (512x2048)
    shapes_counts = [
        ((2048, 5632), 60),
        ((2048, 2048), 40),
        ((512, 2048), 40),
    ]
    std_total = sum(cnt * newton_schulz_flops(r, c, steps=5, mode="standard") for (r, c), cnt in shapes_counts)
    gram_syrk_total = sum(
        cnt * newton_schulz_flops(r, c, steps=5, mode="gram", assume_syrk=True) for (r, c), cnt in shapes_counts
    )
    gram_plain_total = sum(
        cnt * newton_schulz_flops(r, c, steps=5, mode="gram", assume_syrk=False) for (r, c), cnt in shapes_counts
    )
    turbo4_syrk_total = sum(
        cnt * newton_schulz_flops(r, c, steps=4, mode="turbo4", assume_syrk=True) for (r, c), cnt in shapes_counts
    )

    # Sanity-check absolute baseline (~44.29 TFLOPs/step)
    assert 44.0e12 < std_total < 44.6e12, std_total
    # Gram-NS + SYRK cuts 1B Muon FLOPs by >= 45% (44.29 -> ~24.21 TFLOPs)
    syrk_savings = 1.0 - (gram_syrk_total / std_total)
    assert syrk_savings >= 0.45, f"expected >=45% SYRK FLOP savings, got {syrk_savings:.3f}"
    # Even plain-GEMM Gram-NS saves >= 23% overall and > 30% on FFN / > 44% on KV
    assert 1.0 - (gram_plain_total / std_total) >= 0.23
    ffn_std = newton_schulz_flops(2048, 5632, steps=5, mode="standard")
    ffn_gram_syrk = newton_schulz_flops(2048, 5632, steps=5, mode="gram", assume_syrk=True)
    assert 1.0 - (ffn_gram_syrk / ffn_std) >= 0.48
    kv_std = newton_schulz_flops(512, 2048, steps=5, mode="standard")
    kv_gram_plain = newton_schulz_flops(512, 2048, steps=5, mode="gram", assume_syrk=False)
    assert 1.0 - (kv_gram_plain / kv_std) >= 0.44
    # Turbo-NS4 cuts 1B Muon FLOPs by >= 55% with SYRK
    assert 1.0 - (turbo4_syrk_total / std_total) >= 0.55


def test_gram_ns_runtime_rectangular_matmul_reduction(monkeypatch):
    """Spy on torch.mm / symmul to prove Gram-NS cuts rectangular r x c matmuls from 10 -> 2 (-80%)."""
    rect_calls = 0
    sym_calls = 0
    real_mm = torch.mm
    real_symmul = muon_mod.symmul

    def spy_mm(a, b):
        nonlocal rect_calls
        if a.shape != b.shape or a.shape[0] != a.shape[1]:
            rect_calls += 1
        return real_mm(a, b)

    def spy_symmul(x):
        nonlocal sym_calls
        sym_calls += 1
        return real_symmul(x)

    monkeypatch.setattr(torch, "mm", spy_mm)
    monkeypatch.setattr(muon_mod, "symmul", spy_symmul)

    m = torch.randn(32, 96, generator=torch.Generator().manual_seed(5))  # aspect ratio 3.0 > 1.5
    newton_schulz_gram(m, steps=5, coeffs="default")
    # Gram-NS runs exactly 2 rectangular matmuls: A0 = X @ X^T (inside symmul) and final X = Q @ X0
    assert rect_calls == 2, f"expected 2 rectangular matmuls in Gram-NS5, got {rect_calls}"
    # 1 initial X@X^T + 5 A^2 + 4 P^2 = 10 symmetric symmul calls
    assert sym_calls == 10, f"expected 10 symmul calls in Gram-NS5, got {sym_calls}"

    # Verify symmul / symmul_batched exactness
    assert torch.allclose(symmul(m), m @ m.T, atol=1e-6)
    mb = torch.randn(3, 32, 96, generator=torch.Generator().manual_seed(6))
    assert torch.allclose(symmul_batched(mb), torch.bmm(mb, mb.transpose(-2, -1)), atol=1e-6)


# --------------------------------------------------------------------------------------------------------------
# 2. Turbo-NS4 (AOL-preconditioned 4-step NS)
# --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("shape", [(64, 176), (176, 64), (64, 64)])
@pytest.mark.parametrize("coeffs", ["default", "polar_express"])
def test_turbo4_orthogonalisation_error_and_batched_parity(shape, coeffs):
    g = torch.Generator().manual_seed(202)
    gauss = torch.randn(3, *shape, generator=g)
    out_single = torch.stack([newton_schulz_turbo4(gauss[i], steps=4, coeffs=coeffs) for i in range(3)])
    out_batched = newton_schulz_turbo4_batched(gauss, steps=4, coeffs=coeffs)
    assert torch.isfinite(out_single).all() and torch.isfinite(out_batched).all()
    assert (out_single - out_batched).abs().max().item() < 5e-5

    # On Gaussian matrices, 4-step Turbo-Muon matches or beats 5-step standard NS (and beats plain 4-step Polar Express)
    ref5 = newton_schulz_5_batched(gauss, steps=5, coeffs=coeffs)
    sv_ref5 = torch.cat([(torch.linalg.svdvals(ref5[i].double()) - 1.0).abs() for i in range(3)]).mean().item()
    sv_t4 = torch.cat([(torch.linalg.svdvals(out_batched[i].double()) - 1.0).abs() for i in range(3)]).mean().item()
    assert sv_t4 < sv_ref5 + 0.015, (shape, coeffs, sv_t4, sv_ref5)

    # On ill-conditioned spectra, AOL 4-step strictly beats non-AOL 4-step NS
    spec = _spectrum_matrix(*shape, lo=2e-3, seed=11)
    ref4 = newton_schulz_5(spec, steps=4, coeffs=coeffs)
    t4_spec = newton_schulz_turbo4(spec, steps=4, coeffs=coeffs)
    sv_r4 = (torch.linalg.svdvals(ref4.double()) - 1.0).abs().mean().item()
    sv_t4s = (torch.linalg.svdvals(t4_spec.double()) - 1.0).abs().mean().item()
    assert sv_t4s < sv_r4 * 0.85, (shape, coeffs, sv_t4s, sv_r4)


def test_turbo4_handles_zero_rows_and_zero_matrix_finitely():
    z = torch.zeros(32, 64)
    out_z = newton_schulz_turbo4(z)
    assert torch.isfinite(out_z).all() and torch.equal(out_z, torch.zeros_like(z))

    m = torch.randn(32, 64, generator=torch.Generator().manual_seed(9))
    m[0] = 0.0
    m[5] = 0.0
    out_m = newton_schulz_turbo4(m)
    assert torch.isfinite(out_m).all()
    assert out_m[0].abs().max().item() == 0.0 and out_m[5].abs().max().item() == 0.0


def test_hybrid_muon_turbo4_dispatches_4_steps(monkeypatch):
    seen_steps: list[int] = []
    real_t4 = muon_mod.newton_schulz_turbo4_batched

    def spy_t4(G, steps=4, *a, **k):
        seen_steps.append(int(steps))
        return real_t4(G, steps=steps, *a, **k)

    monkeypatch.setattr(muon_mod, "newton_schulz_turbo4_batched", spy_t4)
    p = torch.nn.Parameter(torch.randn(32, 96, generator=torch.Generator().manual_seed(12)))
    opt = HybridMuonAdamW([{"params": [p], "use_muon": True, "lr": 1e-2}], ns_mode="turbo4", batched_ns=True)
    p.grad = torch.randn(32, 96, generator=torch.Generator().manual_seed(13))
    opt.step()
    assert seen_steps == [4]


# --------------------------------------------------------------------------------------------------------------
# 3. Fused NorMuon parity
# --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("orth_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("scale", [1.0, 1e-10, 1e5, 0.0])
def test_normuon_fused_matches_reference(orth_dtype, state_dtype, scale):
    g = torch.Generator().manual_seed(303)
    base = torch.randn(3, 16, 48, generator=g) * torch.linspace(0.1, 5.0, 16).view(1, 16, 1) * scale
    orth = base.to(orth_dtype)

    v_ref = [torch.full((16, 1), 0.25, dtype=state_dtype) for _ in range(3)]
    v_fus = [v.clone() for v in v_ref]
    gen_ref = torch.Generator().manual_seed(77) if state_dtype == torch.bfloat16 else None
    gen_fus = torch.Generator().manual_seed(77) if state_dtype == torch.bfloat16 else None

    out_ref = normuon_normalize_(orth, v_ref, beta2=0.95, generator=gen_ref)
    out_fus = normuon_normalize_fused_(orth, v_fus, beta2=0.95, generator=gen_fus)

    assert out_fus.dtype == out_ref.dtype and out_fus.shape == out_ref.shape
    assert torch.isfinite(out_fus.float()).all()
    if scale == 0.0:
        assert torch.equal(out_fus, torch.zeros_like(out_fus))
    else:
        rtol = 1e-5 if (orth_dtype == torch.float32 and state_dtype == torch.float32) else 2e-2
        atol = 1e-6 * scale if orth_dtype == torch.float32 else 2e-2 * scale
        assert torch.allclose(out_fus.float(), out_ref.float(), rtol=rtol, atol=atol)
        assert torch.allclose(
            out_fus.float().norm(dim=(-2, -1)), orth.float().norm(dim=(-2, -1)), rtol=1e-4 if orth_dtype == torch.float32 else 2e-2
        )
    for vr, vf in zip(v_ref, v_fus):
        assert torch.allclose(vf.float(), vr.float(), rtol=1e-5 if state_dtype == torch.float32 else 2e-2, atol=1e-30)


@pytest.mark.parametrize("batched", [True, False])
def test_hybrid_muon_gram_plus_normuon_matches_standard(batched):
    g = torch.Generator().manual_seed(404)
    w_std = [torch.nn.Parameter(torch.randn(32, 96, generator=g)), torch.nn.Parameter(torch.randn(96, 64, generator=g))]
    w_std[1]._muon_split_dim0 = 3
    w_grm = [torch.nn.Parameter(p.detach().clone()) for p in w_std]
    w_grm[1]._muon_split_dim0 = 3

    opt_std = HybridMuonAdamW(
        [{"params": w_std, "use_muon": True, "lr": 1e-2, "weight_decay": 0.05}],
        batched_ns=batched, normuon=True, ns_coeffs="polar_express", ns_mode="standard",
    )
    opt_grm = HybridMuonAdamW(
        [{"params": w_grm, "use_muon": True, "lr": 1e-2, "weight_decay": 0.05}],
        batched_ns=batched, normuon=True, ns_coeffs="polar_express", ns_mode="gram",
    )
    for _ in range(3):
        grads = [torch.randn(p.shape, generator=g) for p in w_std]
        for p, gr in zip(w_std, grads):
            p.grad = gr.clone()
        for p, gr in zip(w_grm, grads):
            p.grad = gr.clone()
        opt_std.step()
        opt_grm.step()
    for ps, pg in zip(w_std, w_grm):
        assert (ps - pg).abs().max().item() < 5e-5


# --------------------------------------------------------------------------------------------------------------
# 4. SNOO K=1 outer Nesterov math + checkpoint/resume
# --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("outer_lr, outer_mom", [(0.7, 0.6), (0.85, 0.0), (1.0, 0.0)])
def test_snoo_matches_pytorch_sgd_nesterov_exactly(outer_lr, outer_mom):
    m1 = _tiny_model(seed=17, tie_word_embeddings=True)
    m2 = _tiny_model(seed=17, tie_word_embeddings=True)
    snoo = SNOOOuterOptimizer(m1, every=3, outer_lr=outer_lr, outer_momentum=outer_mom, state_dtype="fp32")
    assert snoo.state_bytes(device_type="cpu") > 0
    assert snoo.state_bytes(device_type="cuda") == 0

    # Reference outer SGD(nesterov=True) on detached anchor copies
    ref_anchors = {n: torch.nn.Parameter(p.detach().clone()) for n, p in muon_mod._snoo_canonical_params(m2)}
    sgd = torch.optim.SGD(
        list(ref_anchors.values()), lr=outer_lr, momentum=outer_mom, nesterov=(outer_mom > 0.0)
    )

    g = torch.Generator().manual_seed(505)
    for step in range(1, 10):
        # Simulate identical inner updates on both models
        deltas = {}
        with torch.no_grad():
            for (n1, p1), (n2, p2) in zip(muon_mod._snoo_canonical_params(m1), muon_mod._snoo_canonical_params(m2)):
                assert n1 == n2
                d = 0.01 * torch.randn(p1.shape, generator=g)
                deltas[n1] = d
                p1.add_(d)
                p2.add_(d)
        rec = snoo.step(m1)
        if step % 3 != 0:
            assert rec is None
        else:
            assert rec is not None and rec["outer_step"] == step // 3
            with torch.no_grad():
                for n2, p2 in muon_mod._snoo_canonical_params(m2):
                    ref_anchors[n2].grad = ref_anchors[n2].detach() - p2.detach()
                sgd.step()
                sgd.zero_grad(set_to_none=True)
                for n2, p2 in muon_mod._snoo_canonical_params(m2):
                    p2.copy_(ref_anchors[n2].detach())
            for (_, p1), (_, p2) in zip(muon_mod._snoo_canonical_params(m1), muon_mod._snoo_canonical_params(m2)):
                assert torch.allclose(p1, p2, atol=1e-6, rtol=1e-6)
            # Tied embedding / lm_head share storage and were not double-stepped
            assert m1.lm_head.weight is m1.model.embed_tokens.weight


def test_snoo_bf16_state_and_validation_and_mismatch_errors():
    m = _tiny_model(seed=19)
    with pytest.raises(ValueError, match="snoo_every"):
        SNOOOuterOptimizer(m, every=0)
    with pytest.raises(ValueError, match="snoo_lr"):
        SNOOOuterOptimizer(m, every=2, outer_lr=0.0)
    with pytest.raises(ValueError, match="snoo_momentum"):
        SNOOOuterOptimizer(m, every=2, outer_momentum=1.0)

    snoo = SNOOOuterOptimizer(m, every=2, outer_lr=0.7, outer_momentum=0.6, state_dtype="bf16")
    with torch.no_grad():
        for _, p in muon_mod._snoo_canonical_params(m):
            p.add_(0.01)
    assert snoo.step(m) is None
    assert snoo.step(m) is not None
    assert all(v.dtype == torch.bfloat16 for v in snoo._momentum.values())

    sd = snoo.state_dict()
    with pytest.raises(ValueError, match="format"):
        snoo.load_state_dict({"format": "wrong"})
    bad = copy.deepcopy(sd)
    bad["anchor"].pop(next(iter(bad["anchor"])))
    with pytest.raises(ValueError, match="mismatch"):
        snoo.load_state_dict(bad)


def test_snoo_end_to_end_mid_round_checkpoint_resume_matches_uninterrupted(run_env):
    """Interrupting mid-round (step 4 of snoo_every=3 -> inner_step=1, outer_step=1) and resuming to step 7
    must reproduce the uninterrupted trajectory to atol=1e-6."""
    common = (
        "--total-tokens", "224",
        "--steps", "7",
        "--save-state-every", "0",
        "--milestone-every", "4",
        "--optimizer", "muon",
        "--muon-ns-mode", "gram",
        "--normuon",
        "--snoo-every", "3",
        "--snoo-lr", "0.7",
        "--snoo-momentum", "0.6",
    )
    out_full = run_env["out"] / "full"
    out_res = run_env["out"] / "resumed"

    res_full = train_lm.main(run_env["argv"](*common, "--out", str(out_full)))
    assert res_full["snoo"] == {"every": 3, "outer_lr": 0.7, "outer_momentum": 0.6, "outer_steps": 2, "inner_step": 1}
    assert res_full["muon_ns_mode"] == "gram"

    step4_files = list((out_full / "runs").rglob("*000000004*.pt"))
    assert len(step4_files) == 1, list((out_full / "runs").rglob("*.pt"))
    state_file = step4_files[0]
    payload = _load_state(state_file)
    assert "snoo_state" in payload["extra"]
    assert payload["extra"]["snoo_state"]["inner_step"] == 1
    assert payload["extra"]["snoo_state"]["outer_step"] == 1

    res_p2 = train_lm.main(
        run_env["argv"](*common, "--out", str(out_res), "--resume-state", str(state_file))
    )
    assert res_p2["resumed_from_step"] == 4
    assert res_p2["snoo"] == res_full["snoo"]

    w_full = _load_state(out_full / "training_state.pt")["model_state_dict"]
    w_res = _load_state(out_res / "training_state.pt")["model_state_dict"]
    assert set(w_full.keys()) == set(w_res.keys())
    for k in w_full:
        assert torch.allclose(w_full[k], w_res[k], atol=1e-6, rtol=1e-5), k

    # SNOO events were logged to metrics.jsonl
    events = [json.loads(line) for line in (out_full / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    snoo_events = [e for e in events if e.get("event") == "snoo"]
    assert [e["step"] for e in snoo_events] == [3, 6]

    # Model trained with Gram-NS + NorMuon + SNOO stays 100% exportable (train-only options never leak into config.json)
    rel_dir = Path(res_full["release_dir"])
    saved_cfg = json.loads((rel_dir / "config.json").read_text(encoding="utf-8"))
    assert not any("snoo" in k or "ns_mode" in k for k in saved_cfg)
    check_exportable_config(saved_cfg, allow_softcap_drop=True)


# --------------------------------------------------------------------------------------------------------------
# 5. 0 ULP default parity + CLI validation + legacy resume hygiene
# --------------------------------------------------------------------------------------------------------------
def test_zero_ulp_default_parity():
    g = torch.Generator().manual_seed(606)
    m = torch.randn(32, 96, generator=g)
    mb = torch.randn(3, 32, 96, generator=g)
    assert torch.equal(newton_schulz_5(m), newton_schulz_5(m, steps=5, coeffs="default", mode="standard"))
    assert torch.equal(newton_schulz_5_batched(mb), newton_schulz_5_batched(mb, steps=5, coeffs="default", mode="standard"))

    # Default HybridMuonAdamW vs explicit ns_mode="standard" is bit-identical (0 ULP)
    for batched in (True, False):
        for normuon in (False, True):
            p_def = torch.nn.Parameter(m.clone())
            p_exp = torch.nn.Parameter(m.clone())
            opt_def = HybridMuonAdamW([{"params": [p_def], "use_muon": True, "lr": 1e-2}], batched_ns=batched, normuon=normuon)
            opt_exp = HybridMuonAdamW(
                [{"params": [p_exp], "use_muon": True, "lr": 1e-2}], batched_ns=batched, normuon=normuon, ns_mode="standard"
            )
            gr = torch.randn(m.shape, generator=torch.Generator().manual_seed(607))
            p_def.grad = gr.clone()
            p_exp.grad = gr.clone()
            opt_def.step()
            opt_exp.step()
            assert torch.equal(p_def, p_exp), (batched, normuon)


def test_cli_validation_and_defaults():
    parser = train_lm.build_arg_parser()
    base = parser.parse_args([])
    assert base.muon_ns_mode == "standard"
    assert train_lm.snoo_opts_from_args(base) == {"snoo_every": 0, "snoo_lr": 0.7, "snoo_momentum": 0.6}
    assert NS_MODES == ("standard", "gram", "turbo4")

    # optim_opts_from_args and mu_opts_from_args keep their exact existing contracts
    assert train_lm.optim_opts_from_args(base) == {
        "normuon": False, "normuon_beta2": 0.95, "ns_coeffs": "default", "cautious_wd": False,
        "optim_state_dtype": "fp32", "z_loss_coef": 0.0, "embed_lr_mult": 1.0, "lm_head_lr_mult": 1.0,
    }

    for argv, match in (
        (["--optimizer", "adamw", "--muon-ns-mode", "gram"], "--muon-ns-mode"),
        (["--optimizer", "adamw", "--muon-ns-mode", "turbo4"], "--muon-ns-mode"),
        (["--snoo-every", "-1"], "--snoo-every"),
        (["--snoo-lr", "0"], "--snoo-lr"),
        (["--snoo-momentum", "1.0"], "--snoo-momentum"),
        (["--snoo-momentum", "-0.1"], "--snoo-momentum"),
        (["--snoo-every", "5", "--coordinator", "http://127.0.0.1:9999"], "--snoo-every"),
    ):
        args = parser.parse_args(argv)
        with pytest.raises(ValueError, match=match):
            train_lm._validate_run_args(args)

    # SNOO with AdamW is allowed
    train_lm._validate_run_args(parser.parse_args(["--optimizer", "adamw", "--snoo-every", "10"]))
    # Gram / turbo4 with Muon are allowed
    train_lm._validate_run_args(parser.parse_args(["--optimizer", "muon", "--muon-ns-mode", "gram"]))
    train_lm._validate_run_args(parser.parse_args(["--optimizer", "muon", "--muon-ns-mode", "turbo4"]))


def test_legacy_state_resumes_default_and_refuses_changed_fast_ns_or_snoo(run_env):
    base = ("--total-tokens", "320", "--steps", "2", "--save-state-every", "0", "--optimizer", "muon")
    train_lm.main(run_env["argv"](*base))
    payload = _load_state(run_env["out"] / "training_state.pt")
    assert "snoo_state" not in payload["extra"]  # default off writes no snoo_state
    rc = payload["extra"]["run_config"]
    del rc["muon_ns_mode"]
    del rc["snoo_opts"]
    legacy = run_env["out"] / "legacy_s2.pt"
    torch.save(payload, legacy)

    # Default resume succeeds cleanly
    assert train_lm.main(run_env["argv"](*base, "--resume-state", str(legacy)))["resumed_from_step"] == 2
    # Switching ns_mode or enabling SNOO on a legacy state refuses by name
    with pytest.raises(checkpointing.ResumeMismatchError, match="muon_ns_mode"):
        train_lm.main(run_env["argv"](*base, "--muon-ns-mode", "turbo4", "--resume-state", str(legacy)))
    with pytest.raises(checkpointing.ResumeMismatchError, match="snoo_opts.snoo_every"):
        train_lm.main(run_env["argv"](*base, "--snoo-every", "5", "--resume-state", str(legacy)))
