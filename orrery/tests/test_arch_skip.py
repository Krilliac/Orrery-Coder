"""Residual-pathway options: unet_skips, smear_gate, value_embeds (all default off, all change inference math).

Covers step-0 equivalence with the baseline, gradient flow, the exact U-Net / smear / value-embedding arithmetic,
document-boundary and padding masks, KV-cache generation equality, gradient checkpointing, per-block torch.compile,
config validation, warm start, and refusal by both exporters. CPU only (fp32), tiny configs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from orrery.configuration_orrery import OrreryConfig, validate_core_v2_config
from orrery.export_gguf import check_exportable_config, export_orrery_to_gguf
from orrery.export_hf_qwen3 import export_orrery_to_hf_qwen3
from orrery.modeling_orrery import OrreryCache, OrreryForCausalLM, SmearGate, UNetSkipGates

BOS = 1
FLAGS = {
    "unet_skips": dict(unet_skips=True),
    "smear_gate": dict(smear_gate=True),
    "value_embeds": dict(value_embeds=2),
    "all_three": dict(unet_skips=True, smear_gate=True, value_embeds=1),
}
NEW_KEYS = {
    "unet_skips": {"model.unet_skip_gates.gate"},
    "smear_gate": {"model.smear.weight", "model.smear.bias", "model.smear.scale"},
}


def _cfg(**overrides) -> OrreryConfig:
    base = dict(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_trunk_layers=4, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, max_position_embeddings=64,
    )
    base.update(overrides)
    return OrreryConfig.minimal_pretrain_core(**base)


def _randomize(model: OrreryForCausalLM, seed: int = 0) -> OrreryForCausalLM:
    gen = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.copy_(torch.randn(p.shape, generator=gen) * 0.25)
    return model


def _model(cfg: OrreryConfig, seed: int = 0) -> OrreryForCausalLM:
    torch.manual_seed(seed)
    return _randomize(OrreryForCausalLM(cfg), seed)


def _ids(*rows: list[int]) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.long)


ROW = _ids([BOS, 5, 6, 7, 8, 9, 10, 11, 12, 13])


def _feature_model_from_baseline(flags: dict, seed: int = 0, **cfg_over) -> tuple[OrreryForCausalLM, OrreryForCausalLM]:
    base = _model(_cfg(**cfg_over), seed).eval()
    torch.manual_seed(seed + 100)
    feat = OrreryForCausalLM(_cfg(**flags, **cfg_over)).eval()
    missing, unexpected = feat.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected, unexpected
    return base, feat


def _open_gates(model: OrreryForCausalLM, seed: int = 5) -> None:
    """Move every residual-pathway parameter away from its init so the features are observable."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "unet_skip_gates" in name or "ve_gate" in name:
                p.copy_(0.5 + 0.3 * torch.rand(p.shape, generator=gen))
            elif ".smear." in name:
                if name.endswith("scale"):
                    p.fill_(0.8)
                elif name.endswith("bias"):
                    p.fill_(0.5)
                else:
                    p.copy_(torch.randn(p.shape, generator=gen) * 0.3)


def _logits(model, ids, **kw) -> torch.Tensor:
    with torch.no_grad():
        return model(input_ids=ids, **kw).logits


# ---------------------------------------------------------------------------------------------------------
# defaults, parameters, step-0 equivalence
# ---------------------------------------------------------------------------------------------------------


def test_defaults_are_off_and_add_no_parameters():
    cfg = _cfg()
    assert cfg.unet_skips is False and cfg.smear_gate is False and cfg.value_embeds == 0
    model = OrreryForCausalLM(cfg)
    assert model.model.unet_skip_gates is None and model.model.smear is None and model.model.value_embeds is None
    assert not any(k for k in model.state_dict() if "unet_skip" in k or "smear" in k or "value_embeds" in k or "ve_gate" in k)
    for blk in model.model.trunk:
        assert blk.mixer.ve_gate is None and blk.mixer.ve_table is None
    assert OrreryCache().smear_prev is None


def test_parameter_layout_and_init_values():
    model = OrreryForCausalLM(_cfg(unet_skips=True, smear_gate=True, value_embeds=1))
    sd = model.state_dict()
    assert sd["model.unet_skip_gates.gate"].shape == (2,) and not sd["model.unet_skip_gates.gate"].any()
    assert model.model.smear.scale.item() == 0.0 and model.model.smear.weight.abs().sum().item() == 0.0
    assert model.model.smear.bias.item() == pytest.approx(-3.0)
    assert sd["model.value_embeds.0.weight"].shape == (64, 1 * 16)
    gated = [i for i, blk in enumerate(model.model.trunk) if blk.mixer.ve_gate is not None]
    assert gated == [0, 3]  # first and last k=1 gqa layers, sharing table 0
    assert all(model.model.trunk[i].mixer.ve_table == 0 for i in gated)
    assert all(not model.model.trunk[i].mixer.ve_gate.any() for i in gated)
    # value_embeds=2 over 4 layers: tables 0,1 for layers 0,1 and again 0,1 for layers 2,3
    m2 = OrreryForCausalLM(_cfg(value_embeds=2))
    assert [b.mixer.ve_table for b in m2.model.trunk] == [0, 1, 0, 1]


@pytest.mark.parametrize("name", list(FLAGS))
def test_step0_output_equals_the_baseline_with_the_same_weights(name):
    base, feat = _feature_model_from_baseline(FLAGS[name])
    assert torch.equal(_logits(base, ROW), _logits(feat, ROW))
    base.train(), feat.train()
    assert torch.equal(_logits(base, ROW), _logits(feat, ROW))


@pytest.mark.parametrize("name", list(FLAGS))
def test_opened_gates_change_the_output(name):
    base, feat = _feature_model_from_baseline(FLAGS[name])
    _open_gates(feat)
    assert (_logits(base, ROW) - _logits(feat, ROW)).abs().max() > 1e-3


@pytest.mark.parametrize("name", list(FLAGS))
@pytest.mark.parametrize("opened", [False, True])
def test_gradients_reach_every_new_parameter(name, opened):
    _, feat = _feature_model_from_baseline(FLAGS[name])
    feat.train()
    if opened:
        _open_gates(feat)
    loss = feat(input_ids=ROW, labels=ROW).loss
    loss.backward()
    new = [n for n, p in feat.named_parameters() if any(t in n for t in ("unet_skip", "smear", "value_embeds", "ve_gate"))]
    assert new
    for n in new:
        g = dict(feat.named_parameters())[n].grad
        assert g is not None and torch.isfinite(g).all(), n
    if not opened:
        # at init the gates must be trainable (non-zero grad); the tables only learn once their gate has left 0
        for n in new:
            g = dict(feat.named_parameters())[n].grad
            if "value_embeds" in n:
                assert not g.any(), n
            elif n.endswith("smear.weight") or n.endswith("smear.bias"):
                assert not g.any(), n  # scaled by smear.scale == 0
            else:
                assert g.abs().sum() > 0, n
    else:
        for n in new:
            assert dict(feat.named_parameters())[n].grad.abs().sum() > 0, n


# ---------------------------------------------------------------------------------------------------------
# exact arithmetic
# ---------------------------------------------------------------------------------------------------------


def test_unet_skip_pairs_mirror_the_stack_and_skip_the_middle_layer():
    cfg = _cfg(num_trunk_layers=5, unet_skips=True)
    model = _model(cfg).eval()
    gates = [0.7, -0.4]
    with torch.no_grad():
        model.model.unet_skip_gates.gate.copy_(torch.tensor(gates))
    outs: dict[int, torch.Tensor] = {}
    ins: dict[int, torch.Tensor] = {}
    for i, blk in enumerate(model.model.trunk):
        blk.register_forward_hook(lambda m, a, k, o, i=i: outs.__setitem__(i, o[0].detach()), with_kwargs=True)
        blk.register_forward_pre_hook(lambda m, a, k, i=i: ins.__setitem__(i, (a[0] if a else k["hidden_states"]).detach()), with_kwargs=True)
    _logits(model, ROW)
    assert torch.equal(ins[1], outs[0])  # the encoder side is a plain chain
    assert torch.allclose(ins[2], outs[1])  # the middle layer of an odd stack has no skip
    assert torch.allclose(ins[3], outs[2] + gates[1] * outs[1], atol=1e-6)  # position 3 <- layer 1
    assert torch.allclose(ins[4], outs[3] + gates[0] * outs[0], atol=1e-6)  # position 4 <- layer 0


def test_unet_skips_span_prelude_trunk_and_coda():
    cfg = OrreryConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_prelude_layers=1, num_trunk_layers=2, num_coda_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=64, use_loop_cond=False,
        logit_softcap=0.0, unet_skips=True,
    )
    model = _model(cfg).eval()
    assert model.model.unet_skip_gates.gate.shape == (2,)
    with torch.no_grad():
        model.model.unet_skip_gates.gate.copy_(torch.tensor([1.0, 0.0]))
    pre_out = {}
    coda_in = {}
    model.model.prelude[0].register_forward_hook(lambda m, a, o: pre_out.__setitem__("o", o[0].detach()))
    model.model.trunk[1].register_forward_hook(lambda m, a, o: pre_out.__setitem__("t1", o[0].detach()))
    model.model.coda[0].register_forward_pre_hook(
        lambda m, a, k: coda_in.__setitem__("i", (a[0] if a else k["hidden_states"]).detach()), with_kwargs=True
    )
    _logits(model, ROW)
    assert torch.allclose(coda_in["i"], pre_out["t1"] + pre_out["o"], atol=1e-6)


def test_smear_gate_unit_arithmetic_and_masks():
    gate = SmearGate(32)
    torch.manual_seed(0)
    x = torch.randn(2, 6, 32)
    with torch.no_grad():
        gate.scale.fill_(1.0)
        gate.bias.fill_(40.0)  # sigmoid == 1
    out, last = gate(x)
    assert torch.equal(out[:, 0], x[:, 0]) and torch.allclose(out[:, 1:], x[:, 1:] + x[:, :-1])
    assert torch.equal(last, x[:, -1:])
    prev = torch.randn(2, 1, 32)
    out, _ = gate(x, prev=prev)
    assert torch.allclose(out[:, 0], x[:, 0] + prev[:, 0]) and torch.allclose(out[:, 1:], x[:, 1:] + x[:, :-1])
    boundary = torch.zeros(2, 6, dtype=torch.bool)
    boundary[0, 3] = True
    out, _ = gate(x, boundary=boundary)
    assert torch.equal(out[0, 3], x[0, 3]) and torch.allclose(out[0, 4], x[0, 4] + x[0, 3])
    assert torch.allclose(out[1, 3], x[1, 3] + x[1, 2])
    valid = torch.ones(2, 6, dtype=torch.long)
    valid[1, :2] = 0  # left padding
    out, _ = gate(x, valid=valid)
    assert torch.equal(out[1, 2], x[1, 2]) and torch.allclose(out[1, 3], x[1, 3] + x[1, 2])
    # a closed gate (scale 0) is the identity, bit for bit
    gate.reset_parameters()
    out, _ = gate(x, prev=prev)
    assert torch.equal(out, x)
    # bf16 input keeps its dtype
    out, last = gate(x.bfloat16())
    assert out.dtype == torch.bfloat16 and last.dtype == torch.bfloat16


def test_value_embedding_is_gate_times_table_row_added_to_v():
    cfg = _cfg(value_embeds=1, num_trunk_layers=2)
    model = _model(cfg).eval()
    attn0 = model.model.trunk[0].mixer
    with torch.no_grad():
        attn0.ve_gate.fill_(0.6)
        model.model.trunk[1].mixer.ve_gate.fill_(0.0)
    seen = {}
    attn0.register_forward_hook(lambda m, a, k, o: seen.__setitem__("kw", k), with_kwargs=True)
    _logits(model, ROW)
    assert "value_embed" in seen["kw"]
    assert torch.equal(seen["kw"]["value_embed"], model.model.value_embeds[0](ROW))
    # closing layer 0's gate changes the logits: its V term was live
    base = _logits(model, ROW)
    with torch.no_grad():
        attn0.ve_gate.fill_(0.0)
    assert (base - _logits(model, ROW)).abs().max() > 1e-4


def test_smear_respects_document_boundaries_under_intra_doc_mask():
    doc_row = _ids([BOS, 5, 6, 7, BOS, 9, 10, 11, 12])
    model = _model(_cfg(smear_gate=True, intra_doc_mask=True)).train()
    _open_gates(model)
    with torch.no_grad():
        model.model.smear.scale.fill_(1.0)
        model.model.smear.bias.fill_(5.0)
        packed = model(input_ids=doc_row).logits
        second_alone = model(input_ids=doc_row[:, 4:]).logits
        first_alone = model(input_ids=doc_row[:, :4]).logits
    assert (packed[:, 4:] - second_alone).abs().max() < 1e-5
    assert (packed[:, :4] - first_alone).abs().max() < 1e-5
    # negative control: without intra_doc_mask the packed second document is smeared from the first
    leaky = _model(_cfg(smear_gate=True, intra_doc_mask=False)).train()
    leaky.load_state_dict(model.state_dict())
    with torch.no_grad():
        leaky_packed = leaky(input_ids=doc_row).logits
        leaky_alone = leaky(input_ids=doc_row[:, 4:]).logits
    assert (leaky_packed[:, 4] - leaky_alone[:, 0]).abs().max() > 1e-3


def test_smear_is_causal():
    model = _model(_cfg(smear_gate=True)).eval()
    _open_gates(model)
    a = ROW.clone()
    b = ROW.clone()
    b[0, 6:] = 40
    la, lb = _logits(model, a), _logits(model, b)
    assert torch.equal(la[:, :6], lb[:, :6])
    assert (la[:, 6:] - lb[:, 6:]).abs().max() > 1e-4


# ---------------------------------------------------------------------------------------------------------
# KV-cache generation
# ---------------------------------------------------------------------------------------------------------


def _open_all(name: str, seed: int = 0, **cfg_over) -> OrreryForCausalLM:
    model = _model(_cfg(**FLAGS[name], **cfg_over), seed).eval()
    _open_gates(model)
    return model


@pytest.mark.parametrize("name", list(FLAGS))
def test_prefill_plus_cached_decode_equals_the_full_forward(name):
    model = _open_all(name)
    full = _logits(model, ROW)
    for split in (1, 4):
        with torch.no_grad():
            first = model(input_ids=ROW[:, :split], use_cache=True)
            cache = first.past_key_values
            steps = [first.logits]
            for t in range(split, ROW.shape[1]):
                step = model(input_ids=ROW[:, t : t + 1], past_key_values=cache, use_cache=True)
                cache = step.past_key_values
                steps.append(step.logits)
        assert (torch.cat(steps, dim=1) - full).abs().max() < 1e-5, (name, split)
    # a multi-token continuation chunk after the prefill
    with torch.no_grad():
        first = model(input_ids=ROW[:, :3], use_cache=True)
        rest = model(input_ids=ROW[:, 3:], past_key_values=first.past_key_values, use_cache=True)
    assert (rest.logits - full[:, 3:]).abs().max() < 1e-5


@pytest.mark.parametrize("name", list(FLAGS))
def test_generate_is_identical_with_and_without_the_cache(name):
    model = _open_all(name)
    prompt = ROW[:, :5]
    kw = dict(max_new_tokens=10, do_sample=False, pad_token_id=0, eos_token_id=None)
    with torch.no_grad():
        cached = model.generate(prompt, use_cache=True, **kw)
        plain = model.generate(prompt, use_cache=False, **kw)
    assert torch.equal(cached, plain) and cached.shape[1] == 15


@pytest.mark.parametrize("name", ["smear_gate", "all_three"])
def test_left_padded_batch_generation_matches_each_row_alone(name):
    model = _open_all(name)
    short = _ids([BOS, 20, 21, 22])
    long = _ids([BOS, 30, 31, 32, 33, 34])
    batch = torch.cat([torch.cat([torch.zeros(1, 2, dtype=torch.long), short], dim=1), long], dim=0)
    mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
    kw = dict(max_new_tokens=6, do_sample=False, pad_token_id=0, eos_token_id=None)
    with torch.no_grad():
        both = model.generate(batch, attention_mask=mask, **kw)
        solo_short = model.generate(short, **kw)
        solo_long = model.generate(long, **kw)
    assert torch.equal(both[0, 2:], solo_short[0]) and torch.equal(both[1], solo_long[0])


@pytest.mark.parametrize("name", ["smear_gate", "all_three"])
def test_left_padding_does_not_leak_into_the_first_real_token_logits(name):
    model = _open_all(name)
    short = _ids([BOS, 20, 21, 22])
    padded = torch.cat([torch.full((1, 3), 7, dtype=torch.long), short], dim=1)  # pad rows hold a real token id
    mask = torch.tensor([[0, 0, 0, 1, 1, 1, 1]])
    solo = _logits(model, short)
    with_pad = _logits(model, padded, attention_mask=mask)[:, 3:]
    assert (solo - with_pad).abs().max() < 1e-5


def test_cache_bookkeeping_for_smear_prev():
    model = _open_all("smear_gate")
    with torch.no_grad():
        cache = model(input_ids=ROW, use_cache=True).past_key_values
    assert cache.smear_prev.shape == (1, 1, 32) and cache.batch_size == 1 and not cache.is_croppable
    cache.batch_repeat_interleave(3)
    assert cache.smear_prev.shape[0] == 3 and cache.batch_size == 3
    cache.batch_select_indices(torch.tensor([2, 0]))
    assert cache.smear_prev.shape[0] == 2
    with pytest.raises(NotImplementedError):
        cache.crop(2)
    cache.reset()
    assert cache.smear_prev is None
    # a read-only continuation (use_cache=False) must not move the stored previous row
    with torch.no_grad():
        cache = model(input_ids=ROW[:, :4], use_cache=True).past_key_values
        before = cache.smear_prev.clone()
        model(input_ids=ROW[:, 4:6], past_key_values=cache, use_cache=False)
    assert torch.equal(cache.smear_prev, before)


def test_value_embeds_and_inputs_embeds_conflict_is_explicit():
    model = _open_all("value_embeds")
    emb = model.get_input_embeddings()(ROW)
    with pytest.raises(ValueError, match="input_ids"):
        model(inputs_embeds=emb)


# ---------------------------------------------------------------------------------------------------------
# training plumbing: gradient checkpointing, per-block compile, warm start
# ---------------------------------------------------------------------------------------------------------


def _grads(model: OrreryForCausalLM, ckpt: bool):
    model.zero_grad(set_to_none=True)
    model.model.gradient_checkpointing = ckpt
    out = model(input_ids=ROW, labels=ROW)
    out.loss.backward()
    model.model.gradient_checkpointing = False
    return out.loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def test_gradient_checkpointing_matches_for_all_three():
    model = _open_all("all_three").train()
    loss_a, g_a = _grads(model, False)
    loss_b, g_b = _grads(model, True)
    assert abs(float(loss_a - loss_b)) < 1e-6
    assert g_a.keys() == g_b.keys() and any("value_embeds" in n for n in g_a)
    for n in g_a:
        assert (g_a[n] - g_b[n]).abs().max() < 1e-5, n


def test_per_block_compile_keeps_cross_block_state_outside_the_compiled_block():
    pytest.importorskip("torch._dynamo")
    model = _open_all("all_three").train()
    eager = model(input_ids=ROW, labels=ROW).loss.detach()
    for grp in (model.model.prelude, model.model.trunk, model.model.coda):
        for i in range(len(grp)):
            grp[i] = torch.compile(grp[i], backend="eager", dynamic=False)
    loss = model(input_ids=ROW, labels=ROW).loss
    loss.backward()
    assert abs(float(loss.detach() - eager)) < 1e-5
    grads = {n: p.grad for n, p in model.named_parameters() if any(t in n for t in ("unet_skip", "ve_gate", "smear"))}
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads.values())


def test_warm_start_from_a_checkpoint_without_the_flags_initialises_the_gates(tmp_path):
    off = _model(_cfg())
    off.save_pretrained(tmp_path / "ckpt")
    for _ in range(3):
        torch.empty(1024).fill_(float("nan"))
        warm = OrreryForCausalLM.from_pretrained(tmp_path / "ckpt", unet_skips=True, smear_gate=True, value_embeds=1)
        sd = dict(warm.named_parameters())
        assert not sd["model.unet_skip_gates.gate"].any()
        assert sd["model.smear.scale"].item() == 0.0 and sd["model.smear.bias"].item() == pytest.approx(-3.0)
        assert not sd["model.smear.weight"].any()
        for i in (0, 3):
            assert sd[f"model.trunk.{i}.mixer.ve_gate"].item() == 0.0
        assert torch.isfinite(sd["model.value_embeds.0.weight"]).all()
        assert torch.equal(_logits(warm.eval(), ROW), _logits(off.eval(), ROW))


def test_save_and_reload_roundtrip_keeps_the_features():
    model = _open_all("all_three")
    again = OrreryForCausalLM(OrreryConfig.from_dict(model.config.to_dict())).eval()
    again.load_state_dict(model.state_dict())
    assert again.config.unet_skips and again.config.smear_gate and again.config.value_embeds == 1
    assert torch.equal(_logits(model, ROW), _logits(again, ROW))


def test_parameter_summary_counts_one_row_per_token_for_value_embeds():
    off = OrreryForCausalLM(_cfg()).parameter_summary()
    on = OrreryForCausalLM(_cfg(value_embeds=2))
    s = on.parameter_summary()
    table = 2 * 64 * 16
    extra_gate = 4  # one scalar gate per gqa layer
    assert s["total_params"] == off["total_params"] + table + extra_gate
    assert s["active_params_per_token"] == off["active_params_per_token"] + extra_gate + 2 * 16


def test_optimizer_routes_new_parameters_to_adam_without_decay():
    from orrery.muon import HybridMuonAdamW

    model = OrreryForCausalLM(_cfg(unet_skips=True, smear_gate=True, value_embeds=1))
    opt = HybridMuonAdamW.from_model(model)
    muon_ids = {id(p) for g in opt.param_groups if g.get("use_muon") for p in g["params"]}
    nodecay_ids = {id(p) for g in opt.param_groups if not g.get("use_muon") and g["weight_decay"] == 0.0 for p in g["params"]}
    for n, p in model.named_parameters():
        if any(t in n for t in ("unet_skip", "smear", "value_embeds", "ve_gate")):
            assert id(p) not in muon_ids, n
            assert id(p) in nodecay_ids, n


# ---------------------------------------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "over, match",
    [
        (dict(value_embeds=-1), "value_embeds"),
        (dict(value_embeds=True), "value_embeds"),
        (dict(value_embeds=1.5), "value_embeds"),
        (dict(value_embeds=3), "at least 6 gqa layers"),
        (dict(unet_skips="yes"), "unet_skips must be a bool"),
        (dict(smear_gate=1), "smear_gate must be a bool"),
        (dict(unet_skips=True, num_recursions=2), "num_recursions == 1"),
        (dict(value_embeds=1, num_recursions=2), "num_recursions == 1"),
        (dict(unet_skips=True, num_trunk_layers=1), "at least 2 layers"),
    ],
)
def test_config_validation(over, match):
    with pytest.raises(ValueError, match=match):
        _cfg(**over)


def test_value_embeds_counts_only_gqa_layers_and_the_adaptive_loop_is_refused():
    hybrid = dict(
        num_trunk_layers=4, trunk_layer_types=["gqa", "deltanet", "deltanet", "gqa"], deltanet_heads=2, deltanet_head_dim=16,
        deltanet_chunk_size=16,
    )
    cfg = _cfg(value_embeds=1, **hybrid)
    model = OrreryForCausalLM(cfg)
    assert [b.mixer.ve_table for b in model.model.trunk if b.layer_type == "gqa"] == [0, 0]
    assert all(not hasattr(b.mixer, "ve_gate") for b in model.model.trunk if b.layer_type == "deltanet")
    with pytest.raises(ValueError, match="at least 4 gqa layers"):
        _cfg(value_embeds=2, **hybrid)
    for flag in ("unet_skips", "value_embeds"):
        cfg = _cfg()
        setattr(cfg, flag, True if flag == "unet_skips" else 1)
        cfg.use_adaptive_loop = True
        with pytest.raises(ValueError, match="adaptive"):
            validate_core_v2_config(cfg)
    # attributes set after __init__ (from_pretrained kwargs) are validated again by OrreryModel.__init__
    cfg = _cfg()
    cfg.value_embeds = 99
    with pytest.raises(ValueError, match="gqa layers"):
        OrreryForCausalLM(cfg)


def test_runtime_recursion_override_is_refused():
    model = _open_all("unet_skips")
    with pytest.raises(ValueError, match="one pass"):
        model(input_ids=ROW, num_recursions=2)


# ---------------------------------------------------------------------------------------------------------
# export: both exporters refuse every flag
# ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "flag, value",
    [("unet_skips", True), ("smear_gate", True), ("value_embeds", 1), ("value_embeds", 3)],
)
def test_check_exportable_config_refuses_the_flag(flag, value):
    cfg = _cfg().to_dict()
    assert check_exportable_config(dict(cfg), allow_softcap_drop=True) == 0.0
    cfg[flag] = value
    with pytest.raises(ValueError, match=flag):
        check_exportable_config(cfg, allow_softcap_drop=True)


@pytest.mark.parametrize("name", list(FLAGS))
def test_gguf_and_hf_qwen3_exporters_refuse_a_checkpoint_with_the_flag(tmp_path, name):
    model = _model(_cfg(**FLAGS[name], logit_softcap=0.0, use_loop_cond=False))
    ckpt = tmp_path / "ckpt"
    model.save_pretrained(ckpt, safe_serialization=True)
    match = {"unet_skips": "unet_skips", "smear_gate": "smear_gate", "value_embeds": "value_embeds", "all_three": "unet_skips"}[name]
    with pytest.raises(ValueError, match=match):
        export_orrery_to_gguf(ckpt, tmp_path / "out.gguf")
    with pytest.raises(ValueError, match=match):
        export_orrery_to_hf_qwen3(ckpt, tmp_path / "hf")
    assert not (tmp_path / "out.gguf").exists() and not (tmp_path / "hf").exists()
