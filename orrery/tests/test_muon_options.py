"""Training-dynamics options (NorMuon, Polar Express NS coefficients, cautious weight decay, z-loss, embed/head LR
multipliers): every option is off by default, each one has a numerical check, and a model trained with all of them on
still exports to plain Qwen3 (they are train-only)."""
from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import types

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.checkpointing as checkpointing
import orrery.muon as muon_mod
from orrery import train_lm
from orrery.configuration_orrery import OrreryConfig
from orrery.modeling_orrery import OrreryForCausalLM
from orrery.tests.test_training_fixes import _load_state, run_env  # noqa: F401  (run_env is a fixture)
from orrery.muon import (
    HybridMuonAdamW,
    _cautious_decay_,
    _cautious_decay_foreach_,
    newton_schulz_5,
    newton_schulz_5_batched,
    normuon_normalize_,
    ns_coeff_schedule,
)


def _cfg(**overrides) -> OrreryConfig:
    base = dict(
        vocab_size=128, hidden_size=64, intermediate_size=96, num_prelude_layers=0, num_trunk_layers=2,
        num_coda_layers=0, num_attention_heads=4, num_key_value_heads=2, use_loop_cond=False, logit_softcap=0.0,
        max_position_embeddings=64, tie_word_embeddings=True, use_chunked_ce=False,
    )
    base.update(overrides)
    return OrreryConfig(**base)


def _model(seed: int = 0, **overrides) -> OrreryForCausalLM:
    torch.manual_seed(seed)
    return OrreryForCausalLM(_cfg(**overrides)).float()


def _batch(seed: int = 0, bsz: int = 2, seq: int = 17, vocab: int = 128, masked: bool = True):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, vocab, (bsz, seq), generator=g)
    y = x.clone()
    if masked:
        y[0, :5] = -100  # prompt-masked positions must not enter the CE or the z-loss
    return x, y


# --------------------------------------------------------------------------------------------------------------
# Newton-Schulz coefficient schedules
# --------------------------------------------------------------------------------------------------------------
def test_default_schedule_is_the_original_fixed_quintic():
    assert ns_coeff_schedule("default", 5) == ((3.4445, -4.7750, 2.0315),) * 5
    with pytest.raises(ValueError, match="ns_coeffs"):
        ns_coeff_schedule("bogus", 5)


def test_polar_express_schedule_shape_and_five_step_envelope():
    sched = ns_coeff_schedule("polar_express", 5)
    assert len(sched) == 5 and len(set(sched)) == 5
    assert len(ns_coeff_schedule("polar_express", 12)) == 12
    assert ns_coeff_schedule("polar_express", 12)[-1] == (1.875, -1.25, 0.375)  # tail repeats the fixed point
    x = torch.logspace(-3, 0, 4000, dtype=torch.float64)
    for a, b, c in sched:
        x = a * x + b * x**3 + c * x**5
    assert 0.8 <= x.min().item() and x.max().item() <= 1.2, (x.min().item(), x.max().item())
    # the single fixed quintic only reaches ~[0.47, 1.2] on the same interval
    y = torch.logspace(-3, 0, 4000, dtype=torch.float64)
    for a, b, c in ns_coeff_schedule("default", 5):
        y = a * y + b * y**3 + c * y**5
    assert y.min().item() < 0.6


def _spectrum_matrix(rows: int, cols: int, lo: float, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    k = min(rows, cols)
    u, _ = torch.linalg.qr(torch.randn(rows, k, generator=g, dtype=torch.float64))
    v, _ = torch.linalg.qr(torch.randn(cols, k, generator=g, dtype=torch.float64))
    s = torch.logspace(math.log10(lo), 0.0, k, dtype=torch.float64)
    return ((u * s) @ v.T).float()


@pytest.mark.parametrize("shape", [(64, 64), (48, 128), (128, 48)])
def test_polar_express_orthogonalises_better_than_default(shape):
    # Spectra spread over [2e-3, 1] (before the Frobenius pre-normalisation, which shrinks every value further) plus
    # gaussian matrices (a square gaussian has singular values below the 1e-3 design floor of the schedule).
    mats = [_spectrum_matrix(*shape, lo=2e-3, seed=s) for s in range(4)]
    mats += [torch.randn(*shape, generator=torch.Generator().manual_seed(40 + i)) for i in range(2)]
    dev = {"default": [], "polar_express": []}
    worst = {"default": 0.0, "polar_express": 0.0}
    for i, m in enumerate(mats):
        for name in dev:
            out = newton_schulz_5(m, steps=5, coeffs=name)
            assert torch.isfinite(out).all()
            d = (torch.linalg.svdvals(out.double()) - 1.0).abs()
            dev[name].append(d)
            if i < 4 or shape[0] != shape[1]:  # inside the design interval
                worst[name] = max(worst[name], d.max().item())
    mean_def = torch.cat(dev["default"]).mean().item()
    mean_pe = torch.cat(dev["polar_express"]).mean().item()
    assert mean_pe < 0.7 * mean_def, (mean_pe, mean_def)
    assert worst["polar_express"] < 0.35 and worst["polar_express"] < worst["default"], worst


def test_polar_express_batched_matches_single_and_default_is_untouched():
    torch.manual_seed(3)
    mats = torch.randn(4, 32, 80)
    for name in ("default", "polar_express"):
        ref = torch.stack([newton_schulz_5(mats[i], steps=5, coeffs=name) for i in range(4)])
        got = newton_schulz_5_batched(mats, steps=5, coeffs=name)
        assert (ref - got).abs().max().item() < 1e-5
    # calling without ``coeffs`` is exactly the "default" schedule
    assert torch.equal(newton_schulz_5(mats[0], steps=5), newton_schulz_5(mats[0], steps=5, coeffs="default"))


# --------------------------------------------------------------------------------------------------------------
# NorMuon
# --------------------------------------------------------------------------------------------------------------
def test_normuon_normalize_preserves_frobenius_norm_and_equalises_rows():
    torch.manual_seed(1)
    o = torch.randn(3, 8, 16) * torch.linspace(0.1, 5.0, 8).view(1, 8, 1)  # rows at very different scales
    views = [torch.zeros(8, 1) for _ in range(3)]
    out = normuon_normalize_(o, views, beta2=0.0)  # beta2 = 0: v is the current mean square, rows fully equalised
    assert torch.allclose(out.norm(dim=(-2, -1)), o.norm(dim=(-2, -1)), rtol=1e-5)
    row_rms = out.pow(2).mean(-1).sqrt()
    assert (row_rms.max(-1).values / row_rms.min(-1).values).max().item() < 1.0001
    assert all(torch.allclose(v, o[i].pow(2).mean(-1, keepdim=True)) for i, v in enumerate(views))  # written in place
    # beta2 > 0 accumulates across calls
    v2 = [torch.zeros(8, 1)]
    normuon_normalize_(o[:1], v2, beta2=0.9)
    assert torch.allclose(v2[0], 0.1 * o[0].pow(2).mean(-1, keepdim=True))


def test_polar_express_normalises_like_the_reference_and_default_does_not():
    torch.manual_seed(12)
    g = torch.randn(24, 40)

    def manual(coeffs: str, inflate: float):
        x = g.T if g.size(0) > g.size(1) else g
        x = x / (x.norm() * inflate + 1e-7)
        for a, b, c in ns_coeff_schedule(coeffs, 5):
            A = x @ x.T
            x = a * x + (b * A + c * (A @ A)) @ x
        return x.T if g.size(0) > g.size(1) else x

    assert torch.allclose(newton_schulz_5(g, steps=5, coeffs="polar_express"), manual("polar_express", 1.01), atol=1e-6)
    assert torch.allclose(newton_schulz_5(g, steps=5), manual("default", 1.0), atol=1e-6)
    stack = torch.randn(3, 24, 40)
    ref = torch.stack([newton_schulz_5(stack[i], steps=5, coeffs="polar_express") for i in range(3)])
    assert torch.allclose(newton_schulz_5_batched(stack, steps=5, coeffs="polar_express"), ref, atol=1e-5)


def test_normuon_runs_on_the_fp32_ns_output_in_both_paths_with_bf16_params(monkeypatch):
    seen: list[torch.dtype] = []
    real = muon_mod.normuon_normalize_

    def spy(orth, views, beta2, *a, **k):
        seen.append(orth.dtype)
        return real(orth, views, beta2, *a, **k)

    monkeypatch.setattr(muon_mod, "normuon_normalize_", spy)
    torch.manual_seed(14)
    grads_seq = [[torch.randn(48, 64), torch.randn(96, 64)] for _ in range(2)]
    results = {}
    for batched in (True, False):
        seen.clear()
        ps = [torch.nn.Parameter((0.05 * q.detach()).to(torch.bfloat16)) for q in _muon_pair()]
        for q in ps:
            q._muon_split_dim0 = 3 if q.shape[0] == 96 else 1
        _run_muon(ps, [[g.to(torch.bfloat16) for g in gs] for gs in grads_seq], batched=batched, normuon=True)
        assert seen and set(seen) == {torch.float32}, (batched, set(seen))
        assert all(q.dtype == torch.bfloat16 and torch.isfinite(q.float()).all() for q in ps)
        results[batched] = ps
    for a, b in zip(results[True], results[False]):
        assert (a.float() - b.float()).abs().max().item() < 2e-2


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cautious_decay_foreach_matches_the_per_parameter_form(dtype):
    torch.manual_seed(15)
    shapes = [(8, 8), (5, 13), (32,)]
    base = [torch.randn(*sh).to(dtype) for sh in shapes]
    dirs = [torch.randn(*sh).to(dtype) for sh in shapes]
    dirs[0][0, 0] = 0.0  # a zero product is not decayed
    loop = [b.clone() for b in base]
    for q, d in zip(loop, dirs):
        _cautious_decay_(q, d, 0.05)
    fused = [b.clone() for b in base]
    _cautious_decay_foreach_(fused, dirs, 0.05)
    assert all(torch.equal(x, y) for x, y in zip(loop, fused))
    assert any(not torch.equal(x, b) for x, b in zip(fused, base))  # something was decayed
    _cautious_decay_foreach_([], [], 0.05)  # empty list is a no-op


def _muon_pair(seed: int = 0):
    torch.manual_seed(seed)
    w_plain = torch.nn.Parameter(torch.randn(48, 64))
    w_split = torch.nn.Parameter(torch.randn(96, 64))
    w_split._muon_split_dim0 = 3
    return [w_plain, w_split]


def _run_muon(params, grads_seq, *, batched, **kw) -> HybridMuonAdamW:
    opt = HybridMuonAdamW(
        [{"params": params, "use_muon": True, "lr": 1e-2, "weight_decay": 0.1}],
        muon_lr=1e-2, batched_ns=batched, **kw,
    )
    for grads in grads_seq:
        for p, g in zip(params, grads):
            p.grad = g.clone()
        opt.step()
    return opt


@pytest.mark.parametrize("extra", [dict(normuon=True), dict(ns_coeffs="polar_express"), dict(cautious_wd=True),
                                   dict(normuon=True, ns_coeffs="polar_express", cautious_wd=True)])
def test_muon_batched_and_unbatched_paths_agree_with_options(extra):
    torch.manual_seed(5)
    grads_seq = [[torch.randn(48, 64), torch.randn(96, 64)] for _ in range(4)]
    a, b = _muon_pair(), _muon_pair()
    _run_muon(a, grads_seq, batched=True, **extra)
    _run_muon(b, grads_seq, batched=False, **extra)
    for pa, pb in zip(a, b):
        assert torch.isfinite(pa).all()
        assert (pa - pb).abs().max().item() < 1e-5


def test_options_change_the_update_and_defaults_do_not():
    torch.manual_seed(6)
    grads_seq = [[torch.randn(48, 64), torch.randn(96, 64)] for _ in range(3)]
    results = {}
    for name, kw in {
        "base": {}, "explicit_defaults": dict(normuon=False, ns_coeffs="default", cautious_wd=False),
        "normuon": dict(normuon=True), "polar": dict(ns_coeffs="polar_express"), "cautious": dict(cautious_wd=True),
    }.items():
        ps = _muon_pair()
        _run_muon(ps, grads_seq, batched=True, **kw)
        results[name] = ps
    assert all(torch.equal(x, y) for x, y in zip(results["base"], results["explicit_defaults"]))
    for name in ("normuon", "polar", "cautious"):
        assert any((x - y).abs().max().item() > 1e-6 for x, y in zip(results["base"], results[name])), name


def test_normuon_state_is_created_checkpointed_and_restored():
    torch.manual_seed(7)
    grads_seq = [[torch.randn(48, 64), torch.randn(96, 64)] for _ in range(2)]
    ps = _muon_pair()
    opt = _run_muon(ps, grads_seq, batched=True, normuon=True)
    assert opt.state[ps[0]]["normuon_v"].shape == (48, 1)
    assert opt.state[ps[1]]["normuon_v"].shape == (96, 1)  # three stacked 32-row chunks share one [96, 1] buffer
    assert (opt.state[ps[0]]["normuon_v"] > 0).all()
    sd = copy.deepcopy(opt.state_dict())
    ps2 = _muon_pair()
    opt2 = HybridMuonAdamW(
        [{"params": ps2, "use_muon": True, "lr": 1e-2, "weight_decay": 0.1}], muon_lr=1e-2, normuon=True
    )
    opt2.load_state_dict(sd)
    for p, q in zip(ps, ps2):
        assert torch.equal(opt.state[p]["normuon_v"], opt2.state[q]["normuon_v"])
    # no NorMuon buffer without the option
    ps3 = _muon_pair()
    opt3 = _run_muon(ps3, grads_seq, batched=True)
    assert "normuon_v" not in opt3.state[ps3[0]]


def test_option_validation():
    p = torch.nn.Parameter(torch.randn(32, 32))
    with pytest.raises(ValueError, match="ns_coeffs"):
        HybridMuonAdamW([{"params": [p], "use_muon": True}], ns_coeffs="nope")
    with pytest.raises(ValueError, match="normuon_beta2"):
        HybridMuonAdamW([{"params": [p], "use_muon": True}], normuon_beta2=1.0)


# --------------------------------------------------------------------------------------------------------------
# cautious weight decay
# --------------------------------------------------------------------------------------------------------------
def test_cautious_decay_only_where_update_and_param_signs_agree():
    p = torch.tensor([1.0, -1.0, 1.0, -1.0, 0.0])
    u = torch.tensor([1.0, 1.0, -1.0, -1.0, 1.0])
    _cautious_decay_(p, u, 0.1)
    assert torch.allclose(p, torch.tensor([0.9, -1.0, 1.0, -0.9, 0.0]))


@pytest.mark.parametrize("batched", [True, False])
def test_cautious_wd_matches_a_hand_computed_muon_step(batched):
    torch.manual_seed(8)
    p = torch.nn.Parameter(torch.randn(48, 64))
    p0 = p.detach().clone()
    g = torch.randn(48, 64)
    lr, wd, mom = 1e-2, 0.5, 0.95
    opt = HybridMuonAdamW(
        [{"params": [p], "use_muon": True, "lr": lr, "weight_decay": wd}], muon_lr=lr, momentum=mom,
        batched_ns=batched, cautious_wd=True,
    )
    p.grad = g.clone()
    opt.step()
    orth = newton_schulz_5(g * (1.0 + mom), steps=5)  # first step: buf = g, nesterov update = g + mom * g
    mask = (p0 * orth) > 0
    scale = 0.2 * math.sqrt(max(p0.shape))
    expected = p0 - lr * wd * p0 * mask - lr * scale * orth
    assert 0.2 < mask.float().mean().item() < 0.8
    assert (p.detach() - expected).abs().max().item() < 1e-5
    plain = p0 * (1.0 - lr * wd) - lr * scale * orth
    assert (p.detach() - plain).abs().max().item() > 1e-4  # genuinely different from unconditional decay


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cautious_wd_matches_a_hand_computed_adam_step(dtype):
    torch.manual_seed(9)
    p = torch.nn.Parameter(torch.randn(16, 16).to(dtype))
    p0 = p.detach().float().clone()
    g = torch.randn(16, 16).to(dtype)
    lr, wd, b1, b2, eps = 1e-2, 0.5, 0.9, 0.95, 1e-8
    opt = HybridMuonAdamW([{"params": [p], "use_muon": False, "lr": lr, "weight_decay": wd}], cautious_wd=True)
    p.grad = g.clone()
    opt.step()
    gf = g.float()
    m = (1 - b1) * gf
    v = (1 - b2) * gf * gf
    denom = (v.sqrt() / math.sqrt(1 - b2)) + eps
    mask = (m * p0) > 0
    expected = p0 - lr * wd * p0 * mask - (lr / (1 - b1)) * m / denom
    tol = 1e-5 if dtype == torch.float32 else 5e-2
    assert (p.detach().float() - expected).abs().max().item() < tol


# --------------------------------------------------------------------------------------------------------------
# embedding / head LR multipliers
# --------------------------------------------------------------------------------------------------------------
def _group_summary(opt: HybridMuonAdamW, model) -> list[tuple[tuple[str, ...], float, float]]:
    names = {id(p): n for n, p in model.named_parameters()}
    return [(tuple(sorted(names[id(p)] for p in g["params"])), g["lr"], g["weight_decay"]) for g in opt.param_groups]


def test_lr_multipliers_default_to_the_original_group_layout():
    model = _model(tie_word_embeddings=False)
    base = HybridMuonAdamW.from_model(model, adam_lr=1e-3, muon_lr=4e-3)
    same = HybridMuonAdamW.from_model(model, adam_lr=1e-3, muon_lr=4e-3, embed_lr_mult=1.0, lm_head_lr_mult=1.0)
    assert _group_summary(base, model) == _group_summary(same, model)


def test_embed_and_head_lr_multipliers_get_their_own_no_decay_groups():
    model = _model(tie_word_embeddings=False)
    opt = HybridMuonAdamW.from_model(model, adam_lr=1e-3, muon_lr=4e-3, embed_lr_mult=0.5, lm_head_lr_mult=3.0)
    by_name = {names: (lr, wd) for names, lr, wd in _group_summary(opt, model)}
    assert by_name[("model.embed_tokens.weight",)] == (pytest.approx(5e-4), 0.0)
    assert by_name[("lm_head.weight",)] == (pytest.approx(3e-3), 0.0)
    flat = [n for names in by_name for n in names]
    assert len(flat) == len(set(flat)) == len(list(model.named_parameters()))  # every parameter in exactly one group
    # a multiplier on the head only leaves the embedding in the shared group
    opt2 = HybridMuonAdamW.from_model(model, adam_lr=1e-3, muon_lr=4e-3, lm_head_lr_mult=2.0)
    assert ("model.embed_tokens.weight",) not in {names for names, _, _ in _group_summary(opt2, model)}
    with pytest.raises(ValueError, match="> 0"):
        HybridMuonAdamW.from_model(model, embed_lr_mult=0.0)


def test_tied_embedding_takes_the_embed_multiplier():
    model = _model(tie_word_embeddings=True)
    opt = HybridMuonAdamW.from_model(model, adam_lr=1e-3, muon_lr=4e-3, embed_lr_mult=2.0, lm_head_lr_mult=5.0)
    groups = _group_summary(opt, model)
    tied = [g for g in groups if any("embed_tokens" in n or "lm_head" in n for n in g[0])]
    assert len(tied) == 1 and tied[0][1] == pytest.approx(2e-3)


def test_head_multiplier_with_tied_embeddings_warns_instead_of_being_silently_ignored():
    tied = _model(tie_word_embeddings=True)
    with pytest.warns(UserWarning, match="lm_head_lr_mult"):
        HybridMuonAdamW.from_model(tied, adam_lr=1e-3, muon_lr=4e-3, lm_head_lr_mult=2.0)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        HybridMuonAdamW.from_model(tied, adam_lr=1e-3, muon_lr=4e-3, embed_lr_mult=2.0)
        HybridMuonAdamW.from_model(_model(tie_word_embeddings=False), adam_lr=1e-3, muon_lr=4e-3, lm_head_lr_mult=2.0)


def test_embed_multiplier_moves_only_the_input_table_not_value_embeds():
    model = _model(tie_word_embeddings=False, value_embeds=1)
    ve = [n for n, _ in model.named_parameters() if "value_embeds" in n]
    assert ve, "the test model must own value_embeds tables"
    opt = HybridMuonAdamW.from_model(model, adam_lr=1e-3, muon_lr=4e-3, embed_lr_mult=0.5)
    by_name = {names: lr for names, lr, _ in _group_summary(opt, model)}
    assert by_name[("model.embed_tokens.weight",)] == pytest.approx(5e-4)
    scaled = {n for names, lr in by_name.items() if lr == pytest.approx(5e-4) for n in names}
    assert scaled == {"model.embed_tokens.weight"}  # value_embeds stay on the base Adam LR
    base_lr = {n: lr for names, lr, _ in _group_summary(opt, model) for n in names}
    assert all(base_lr[n] == pytest.approx(1e-3) for n in ve)


# --------------------------------------------------------------------------------------------------------------
# z-loss
# --------------------------------------------------------------------------------------------------------------
def _reference_z(model: OrreryForCausalLM, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        logits = model(input_ids=x, return_logits=True, use_cache=False).logits.float()[:, :-1]
    model.train()
    lse = torch.logsumexp(logits, dim=-1)
    valid = (y[:, 1:] != -100).float()
    return (lse.square() * valid).sum() / valid.sum()


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("softcap", [0.0, 6.0])
def test_z_loss_matches_a_reference_and_is_added_to_the_training_loss(chunked, softcap):
    model = _model(use_chunked_ce=chunked, chunked_ce_size=7, logit_softcap=softcap)
    model.train()
    x, y = _batch()
    coef = 1e-2
    base = model(input_ids=x, labels=y, use_cache=False)
    assert base.z_loss is None and torch.equal(base.loss, base.ce_loss)  # default: coefficient 0 -> nothing added
    model.z_loss_coef = coef
    out = model(input_ids=x, labels=y, use_cache=False)
    z_ref = _reference_z(model, x, y)
    assert torch.allclose(out.z_loss, z_ref, rtol=1e-4)
    assert torch.allclose(out.ce_loss, base.ce_loss, rtol=1e-5)  # the reported CE stays pure
    assert torch.allclose(out.loss, out.ce_loss + coef * z_ref, rtol=1e-5)
    pure = model(input_ids=x, labels=y, use_cache=False, return_pure_ce=True)
    assert torch.allclose(pure.loss, out.ce_loss + coef * z_ref, rtol=1e-5)  # the ladder's path keeps the z term
    assert torch.equal(pure.ce_loss, out.ce_loss)


@pytest.mark.parametrize("chunked", [False, True])
def test_z_loss_is_training_only_and_changes_gradients(chunked):
    model = _model(use_chunked_ce=chunked, chunked_ce_size=7)
    x, y = _batch(1)
    model.z_loss_coef = 0.5
    model.eval()
    ev = model(input_ids=x, labels=y, use_cache=False)
    assert ev.z_loss is None and torch.equal(ev.loss, ev.ce_loss)  # evaluation never sees the z-loss
    model.train()
    model.zero_grad()
    model(input_ids=x, labels=y, use_cache=False).loss.backward()
    g_z = model.lm_head.weight.grad.clone()
    model.zero_grad()
    model.z_loss_coef = 0.0
    model(input_ids=x, labels=y, use_cache=False).loss.backward()
    g_0 = model.lm_head.weight.grad.clone()
    assert torch.isfinite(g_z).all() and (g_z - g_0).abs().max().item() > 1e-6


def test_z_loss_chunked_and_unchunked_agree():
    x, y = _batch(2)
    outs = []
    for chunked in (False, True):
        model = _model(use_chunked_ce=chunked, chunked_ce_size=5)
        model.z_loss_coef = 1e-2
        model.train()
        outs.append(model(input_ids=x, labels=y, use_cache=False))
    assert torch.allclose(outs[0].loss, outs[1].loss, rtol=1e-4)
    assert torch.allclose(outs[0].z_loss, outs[1].z_loss, rtol=1e-4)


def test_z_loss_coef_is_a_runtime_knob_not_a_config_field():
    model = _model()
    assert model.z_loss_coef == 0.0
    model.z_loss_coef = 1e-4
    assert "z_loss_coef" not in model.config.to_dict()
    assert "z_loss_coef" not in model.state_dict()


# --------------------------------------------------------------------------------------------------------------
# train_lm CLI / config plumbing
# --------------------------------------------------------------------------------------------------------------
def test_cli_defaults_are_the_baseline_and_flags_round_trip():
    parser = train_lm.build_arg_parser()
    base = train_lm.optim_opts_from_args(parser.parse_args([]))
    assert base == {
        "normuon": False, "normuon_beta2": 0.95, "ns_coeffs": "default", "cautious_wd": False,
        "optim_state_dtype": "fp32", "z_loss_coef": 0.0, "embed_lr_mult": 1.0, "lm_head_lr_mult": 1.0,
    }
    args = parser.parse_args([
        "--normuon", "--normuon-beta2", "0.9", "--ns-coeffs", "polar_express", "--cautious-wd",
        "--z-loss-coef", "1e-4", "--embed-lr-mult", "0.5", "--lm-head-lr-mult", "2",
    ])
    assert train_lm.optim_opts_from_args(args) == {
        "normuon": True, "normuon_beta2": 0.9, "ns_coeffs": "polar_express", "cautious_wd": True,
        "optim_state_dtype": "fp32", "z_loss_coef": 1e-4, "embed_lr_mult": 0.5, "lm_head_lr_mult": 2.0,
    }
    train_lm._validate_run_args(args)  # muon optimizer: all accepted


@pytest.mark.parametrize(
    "argv, match",
    [
        (["--optimizer", "adamw", "--normuon"], "--normuon"),
        (["--optimizer", "adamw", "--cautious-wd"], "--cautious-wd"),
        (["--optimizer", "adamw", "--ns-coeffs", "polar_express"], "--ns-coeffs"),
        (["--optimizer", "adamw", "--embed-lr-mult", "2"], "--embed-lr-mult"),
        (["--optimizer", "adamw", "--lm-head-lr-mult", "2"], "--lm-head-lr-mult"),
        (["--optimizer", "adamw", "--normuon-beta2", "0.9"], "--normuon-beta2"),
        (["--normuon-beta2", "1.0"], "--normuon-beta2"),
        (["--z-loss-coef", "-1"], "--z-loss-coef"),
        (["--embed-lr-mult", "0"], "--embed-lr-mult"),
    ],
)
def test_cli_rejects_invalid_option_combinations(argv, match):
    args = train_lm.build_arg_parser().parse_args(argv)
    with pytest.raises(ValueError, match=match):
        train_lm._validate_run_args(args)


@pytest.mark.parametrize("flag", ["use_delta_head", "use_span_delta"])
def test_z_loss_with_a_delta_or_span_head_is_refused_before_the_model_is_built(flag):
    cfg = types.SimpleNamespace(**{flag: True})
    with pytest.raises(ValueError, match="z-loss-coef"):
        train_lm._refuse_z_loss_with_delta_head(cfg, 1e-4)
    train_lm._refuse_z_loss_with_delta_head(cfg, 0.0)  # coefficient 0 (the default) is fine
    train_lm._refuse_z_loss_with_delta_head(types.SimpleNamespace(), 1e-4)  # no delta head: fine


def test_z_loss_is_allowed_with_adamw():
    args = train_lm.build_arg_parser().parse_args(["--optimizer", "adamw", "--z-loss-coef", "1e-4"])
    train_lm._validate_run_args(args)


# --------------------------------------------------------------------------------------------------------------
# export: all options are train-only, a model trained with them still exports to plain Qwen3
# --------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tok_dir(tmp_path_factory) -> Path:
    from orrery import code_tokenizer as ct
    from orrery.tests.test_export_hf_qwen3 import SAMPLES

    path = tmp_path_factory.mktemp("optim_tok")
    ct.train_code_tokenizer(path, SAMPLES, vocab_size=512, min_frequency=1)
    return path


@pytest.mark.parametrize("tied", [True, False])
def test_model_trained_with_every_option_exports_to_qwen3(tmp_path, tok_dir, tied):
    from transformers import AutoTokenizer, Qwen3ForCausalLM

    from orrery.export_gguf import check_exportable_config
    from orrery.export_hf_qwen3 import export_orrery_to_hf_qwen3
    from orrery.tests.test_export_hf_qwen3 import _logits

    vocab = len(AutoTokenizer.from_pretrained(tok_dir, local_files_only=True))
    torch.manual_seed(7)
    cfg = _cfg(vocab_size=vocab, tie_word_embeddings=tied, use_chunked_ce=True, chunked_ce_size=16,
               max_position_embeddings=256)
    model = OrreryForCausalLM(cfg).float()
    model.z_loss_coef = 1e-3
    opt = HybridMuonAdamW.from_model(
        model, adam_lr=1e-3, muon_lr=4e-3, weight_decay=0.05, normuon=True, ns_coeffs="polar_express",
        cautious_wd=True, embed_lr_mult=0.5, lm_head_lr_mult=2.0,
    )
    x = torch.randint(0, vocab, (2, 24), generator=torch.Generator().manual_seed(1))
    model.train()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=x, labels=x, use_cache=False, return_pure_ce=True)
        assert out.z_loss is not None
        out.loss.backward()
        opt.step()
    assert any("normuon_v" in st for st in opt.state.values())
    model.eval()
    src = tmp_path / "orrery"
    model.save_pretrained(src, safe_serialization=True)
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if (tok_dir / name).is_file():
            (src / name).write_bytes((tok_dir / name).read_bytes())
    saved = json.loads((src / "config.json").read_text(encoding="utf-8"))
    assert not any("z_loss" in k or "normuon" in k or "cautious" in k for k in saved)
    check_exportable_config(saved)
    export_orrery_to_hf_qwen3(src, tmp_path / "hf", role="base", dtype="float32")
    hf = Qwen3ForCausalLM.from_pretrained(tmp_path / "hf", dtype=torch.float32, local_files_only=True).eval()
    ids = torch.randint(0, vocab, (2, 19), generator=torch.Generator().manual_seed(2))
    ref, got = _logits(model, ids), _logits(hf, ids)
    assert (ref - got).abs().max().item() < 1e-4
    assert ref.abs().max().item() > 1e-3


# --------------------------------------------------------------------------------------------------------------
# resume: states written before the optimizer options existed
# --------------------------------------------------------------------------------------------------------------
def _legacy_optim_state(run_env, base):
    """Train two steps with the default options, then strip ``optim_opts`` from the saved run config."""
    train_lm.main(run_env["argv"](*base))
    payload = _load_state(run_env["out"] / "training_state.pt")
    run_config = payload["extra"]["run_config"]
    assert run_config["optim_opts"] == train_lm.optim_opts_from_args(train_lm.build_arg_parser().parse_args([]))
    del run_config["optim_opts"]
    legacy = run_env["out"] / "legacy_optim_state.pt"
    torch.save(payload, legacy)
    return legacy


@pytest.mark.parametrize(
    "flag, value, key",
    [
        ("--normuon", None, "normuon"),
        ("--cautious-wd", None, "cautious_wd"),
        ("--z-loss-coef", "1e-4", "z_loss_coef"),
        ("--embed-lr-mult", "0.5", "embed_lr_mult"),
    ],
)
def test_legacy_state_refuses_an_optimizer_option_by_name(run_env, flag, value, key):
    base = ("--total-tokens", "320", "--steps", "2", "--save-state-every", "0", "--optimizer", "muon")
    legacy = _legacy_optim_state(run_env, base)
    extra = (flag,) if value is None else (flag, value)
    with pytest.raises(checkpointing.ResumeMismatchError, match=f"optim_opts.{key}"):
        train_lm.main(run_env["argv"](*base, *extra, "--resume-state", str(legacy)))


def test_legacy_state_resumes_with_default_optimizer_options(run_env):
    base = ("--total-tokens", "320", "--steps", "2", "--save-state-every", "0", "--optimizer", "muon")
    legacy = _legacy_optim_state(run_env, base)
    assert train_lm.main(run_env["argv"](*base, "--resume-state", str(legacy)))["resumed_from_step"] == 2
