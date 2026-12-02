"""CPU-only tests for the opt-in E4 architecture features:
``attn_output_gate``, ``kv_short_conv`` and ``embed_norm`` (all default off)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.train_lm as train_lm  # noqa: E402
from orrery.configuration_orrery import OrreryConfig  # noqa: E402
from orrery.export_gguf import export_orrery_to_gguf  # noqa: E402
from orrery.grow_model import grow_orrery  # noqa: E402
from orrery.modeling_orrery import (  # noqa: E402
    GroupedQueryAttention,
    KVShortConv,
    OrreryCache,
    OrreryForCausalLM,
)
from orrery.muon import HybridMuonAdamW, build_fused_adamw_with_sparse_engram  # noqa: E402

NEW_KEY_MARKERS = ("attn_gate", "kv_conv", "embed_norm")


def make_cfg(**overrides) -> OrreryConfig:
    base = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_prelude_layers=1,
        num_trunk_layers=2,
        num_coda_layers=1,
        num_recursions=1,
        max_recursions=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        use_engram=False,
        use_loop_cond=True,
        logit_softcap=0.0,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    base.update(overrides)
    return OrreryConfig(**base)


def build(seed: int = 0, **overrides) -> OrreryForCausalLM:
    torch.manual_seed(seed)
    return OrreryForCausalLM(make_cfg(**overrides)).eval()


def randomise_new_params(model: OrreryForCausalLM, seed: int = 123) -> None:
    """Move every new parameter off its init so the features are actually exercised."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(m in name for m in NEW_KEY_MARKERS):
                p.copy_(p + 0.5 * torch.randn(p.shape, generator=g))


def logits_of(model, ids, **kw):
    with torch.no_grad():
        return model(input_ids=ids, **kw).logits


def ids_for(batch=2, length=9, seed=7):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(3, 128, (batch, length), generator=g)


FEATURES = {
    "gate_elementwise": dict(attn_output_gate="elementwise"),
    "gate_headwise": dict(attn_output_gate="headwise"),
    "kv_short_conv": dict(kv_short_conv=4),
    "embed_norm": dict(embed_norm=True),
    "gate_conv": dict(attn_output_gate="elementwise", kv_short_conv=4),
    "all": dict(attn_output_gate="elementwise", kv_short_conv=4, embed_norm=True),
}


# ---------------------------------------------------------------------------
# flags off == today
# ---------------------------------------------------------------------------
def test_flags_off_identical_to_default():
    default = build(seed=3)
    explicit = build(seed=3, attn_output_gate=False, kv_short_conv=0, embed_norm=False)
    sd_d, sd_e = default.state_dict(), explicit.state_dict()
    assert list(sd_d) == list(sd_e)
    assert all(sd_d[k].shape == sd_e[k].shape for k in sd_d)
    assert not any(m in k for k in sd_d for m in NEW_KEY_MARKERS)
    assert default.parameter_summary() == explicit.parameter_summary()
    ids = ids_for()
    assert torch.equal(logits_of(default, ids), logits_of(explicit, ids))


def test_config_defaults_and_roundtrip(tmp_path):
    cfg = make_cfg()
    assert (cfg.attn_output_gate, cfg.kv_short_conv, cfg.embed_norm) == (False, 0, False)
    on = make_cfg(attn_output_gate=True, kv_short_conv=4, embed_norm=True)
    d = on.to_dict()
    # True is the legacy spelling of "elementwise"
    assert (d["attn_output_gate"], d["kv_short_conv"], d["embed_norm"]) == ("elementwise", 4, True)
    back = OrreryConfig.from_dict(d)
    assert (back.attn_output_gate, back.kv_short_conv, back.embed_norm) == ("elementwise", 4, True)
    on.save_pretrained(tmp_path)
    again = OrreryConfig.from_pretrained(tmp_path)
    assert (again.attn_output_gate, again.kv_short_conv, again.embed_norm) == ("elementwise", 4, True)
    head = make_cfg(attn_output_gate="headwise")
    assert OrreryConfig.from_dict(head.to_dict()).attn_output_gate == "headwise"
    assert make_cfg(attn_output_gate="off").attn_output_gate is False
    assert make_cfg(attn_output_gate=None).attn_output_gate is False
    with pytest.raises(ValueError, match="attn_output_gate"):
        make_cfg(attn_output_gate="channelwise")
    # an old config without the fields loads with the features off
    old = {k: v for k, v in d.items() if k not in ("attn_output_gate", "kv_short_conv", "embed_norm")}
    legacy = OrreryConfig.from_dict(old)
    assert (legacy.attn_output_gate, legacy.kv_short_conv, legacy.embed_norm) == (False, 0, False)
    with pytest.raises(ValueError, match="kv_short_conv"):
        make_cfg(kv_short_conv=1)


def test_model_save_load_keeps_new_params(tmp_path):
    model = build(attn_output_gate="headwise", kv_short_conv=3, embed_norm=True)
    randomise_new_params(model)
    model.save_pretrained(tmp_path)
    loaded = OrreryForCausalLM.from_pretrained(tmp_path).eval()
    ids = ids_for()
    assert torch.allclose(logits_of(model, ids), logits_of(loaded, ids), atol=1e-6)
    for name, p in model.state_dict().items():
        if any(m in name for m in NEW_KEY_MARKERS):
            assert torch.equal(p, loaded.state_dict()[name]), name


# ---------------------------------------------------------------------------
# function preservation at init
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("feature", ["gate_elementwise", "gate_headwise", "kv_short_conv", "gate_conv"])
def test_function_preserving_at_init(feature):
    flags = FEATURES[feature]
    off = build(seed=5)
    on = build(seed=99, **flags)
    missing, unexpected = on.load_state_dict(off.state_dict(), strict=False)
    assert not unexpected
    assert missing and all(any(m in k for m in NEW_KEY_MARKERS) for k in missing)
    ids = ids_for()
    assert torch.equal(logits_of(off, ids), logits_of(on, ids))  # bitwise, fp32

    # not vacuous: moving the new params off their init changes the output
    randomise_new_params(on)
    assert not torch.allclose(logits_of(off, ids), logits_of(on, ids), atol=1e-3)


def test_init_values_exact():
    model = build(attn_output_gate="elementwise", kv_short_conv=4, embed_norm=True)
    for m in model.modules():
        if isinstance(m, GroupedQueryAttention):
            assert torch.count_nonzero(m.attn_gate.weight) == 0 and torch.count_nonzero(m.attn_gate.bias) == 0
            assert m.attn_gate.weight.shape == (m.num_heads * m.head_dim, m.hidden_size)
            for w in (m.kv_conv.k_weight, m.kv_conv.v_weight):
                assert w.shape == (m.num_kv_heads * m.head_dim, 1, 4)
                assert torch.all(w[:, 0, -1] == 1.0) and torch.count_nonzero(w[:, 0, :-1]) == 0
    assert torch.all(model.model.embed_norm.weight == 1.0)


def test_embed_norm_applies_rmsnorm_to_embeddings():
    model = build(embed_norm=True)
    ids = ids_for(1, 4)
    with torch.no_grad():
        emb = model.model.embed_tokens(ids)
        expected = emb / torch.sqrt(emb.pow(2).mean(-1, keepdim=True) + model.config.rms_norm_eps)
        assert torch.allclose(model.model.embed_norm(emb), expected, atol=1e-6)
    off = build(seed=0)
    assert not torch.allclose(logits_of(model, ids), logits_of(off, ids), atol=1e-4)


# ---------------------------------------------------------------------------
# causality
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("masked", [False, True])
def test_kv_short_conv_causal(masked):
    model = build(kv_short_conv=4, num_prelude_layers=0, num_coda_layers=0, num_trunk_layers=2)
    randomise_new_params(model)
    ids = ids_for(2, 12)
    t = 7
    perturbed = ids.clone()
    perturbed[:, t] = (perturbed[:, t] + 5) % 120 + 3
    kw = {"attention_mask": torch.ones_like(ids)} if masked else {}
    a, b = logits_of(model, ids, **kw), logits_of(model, perturbed, **kw)
    assert torch.equal(a[:, :t], b[:, :t])
    assert not torch.allclose(a[:, t:], b[:, t:], atol=1e-5)


def test_kv_short_conv_module_no_future_leak():
    conv = KVShortConv(8, 4)
    with torch.no_grad():
        conv.k_weight.normal_()
        conv.v_weight.normal_()
    x = torch.randn(2, 10, 8)
    x2 = x.clone()
    x2[:, 6:] += 1.0
    k1, v1, _ = conv(x, x)
    k2, v2, _ = conv(x2, x2)
    assert torch.equal(k1[:, :6], k2[:, :6]) and torch.equal(v1[:, :6], v2[:, :6])


# ---------------------------------------------------------------------------
# incremental decode == full forward (per feature, recursions 1 and 2)
# ---------------------------------------------------------------------------
def _decode_logits(model, ids, prefill, chunk=1, attention_mask=None):
    cache = OrreryCache()
    outs = []
    with torch.no_grad():
        kw = {}
        if attention_mask is not None:
            kw["attention_mask"] = attention_mask[:, :prefill]
        out = model(input_ids=ids[:, :prefill], past_key_values=cache, use_cache=True, **kw)
        outs.append(out.logits)
        pos = prefill
        while pos < ids.shape[1]:
            end = min(pos + chunk, ids.shape[1])
            kw = {}
            if attention_mask is not None:
                kw["attention_mask"] = attention_mask[:, :end]
            out = model(input_ids=ids[:, pos:end], past_key_values=out.past_key_values, use_cache=True, **kw)
            outs.append(out.logits)
            pos = end
    return torch.cat(outs, dim=1)


@pytest.mark.parametrize("recursions", [1, 2])
@pytest.mark.parametrize("feature", ["gate_elementwise", "gate_headwise", "kv_short_conv", "embed_norm", "all"])
@pytest.mark.parametrize("prefill,chunk", [(5, 1), (1, 1), (2, 3)])
def test_incremental_decode_matches_full_forward(feature, recursions, prefill, chunk):
    model = build(num_recursions=recursions, **FEATURES[feature])
    randomise_new_params(model)
    ids = ids_for(2, 11)
    full = logits_of(model, ids)
    inc = _decode_logits(model, ids, prefill=prefill, chunk=chunk)
    assert torch.allclose(full, inc, atol=2e-5, rtol=2e-5)


def test_kv_conv_cache_layout_and_read_only_continuation():
    model = build(kv_short_conv=4, num_recursions=2)
    randomise_new_params(model)
    ids = ids_for(2, 8)
    cache = OrreryCache()
    with torch.no_grad():
        model(input_ids=ids[:, :6], past_key_values=cache, use_cache=True)
    n_slots = cache._num_slots
    assert sorted(cache.kvconv_state) == [s for s in range(n_slots)]
    kv_dim = model.config.num_key_value_heads * model.config.head_dim
    for k_tail, v_tail in cache.kvconv_state.values():
        assert k_tail.shape == (2, 3, kv_dim) and v_tail.shape == (2, 3, kv_dim)
    assert cache.batch_size == 2
    assert not cache.is_croppable
    snapshot = {s: (k.clone(), v.clone()) for s, (k, v) in cache.kvconv_state.items()}
    # use_cache=False continues against the prefix without mutating it
    with torch.no_grad():
        model(input_ids=ids[:, 6:7], past_key_values=cache, use_cache=False)
    for s, (k, v) in cache.kvconv_state.items():
        assert torch.equal(k, snapshot[s][0]) and torch.equal(v, snapshot[s][1])
    cache.batch_select_indices(torch.tensor([1]))
    assert cache.batch_size == 1
    cache.batch_repeat_interleave(2)
    assert cache.batch_size == 2
    cache.reset()
    assert not cache.kvconv_state


def test_kv_short_conv_left_padding_matches_unpadded():
    model = build(kv_short_conv=4, num_recursions=1)
    randomise_new_params(model)
    ids = ids_for(1, 7)
    ref = logits_of(model, ids)
    pad = 3
    padded = torch.cat([torch.zeros(1, pad, dtype=torch.long) + 9, ids], dim=1)
    mask = torch.cat([torch.zeros(1, pad, dtype=torch.long), torch.ones(1, 7, dtype=torch.long)], dim=1)
    out = logits_of(model, padded, attention_mask=mask)
    assert torch.allclose(out[:, pad:], ref, atol=2e-5, rtol=2e-5)
    # and step-by-step decode on top of a left-padded prefill
    inc = _decode_logits(model, padded, prefill=pad + 3, chunk=1, attention_mask=mask)
    assert torch.allclose(inc[:, pad:], ref, atol=2e-5, rtol=2e-5)


# ---------------------------------------------------------------------------
# parameter counts / optimizer groups
# ---------------------------------------------------------------------------
def test_parameter_summary_counts_new_params():
    base = build().parameter_summary()["total_params"]
    cfg = make_cfg()
    layers = cfg.num_prelude_layers + cfg.num_trunk_layers + cfg.num_coda_layers
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    gate = cfg.hidden_size * q_dim + q_dim
    conv = 2 * kv_dim * 4
    assert build(attn_output_gate="elementwise").parameter_summary()["total_params"] == base + layers * gate
    head = cfg.hidden_size * cfg.num_attention_heads + cfg.num_attention_heads
    assert build(attn_output_gate="headwise").parameter_summary()["total_params"] == base + layers * head
    assert build(kv_short_conv=4).parameter_summary()["total_params"] == base + layers * conv
    assert build(embed_norm=True).parameter_summary()["total_params"] == base + cfg.hidden_size


@pytest.mark.parametrize("mode", ["elementwise", "headwise"])
def test_param_groups_muon_and_adamw(mode):
    model = build(attn_output_gate=mode, kv_short_conv=4, embed_norm=True)
    muon = HybridMuonAdamW.from_model(model)
    adamw = build_fused_adamw_with_sparse_engram(model, fused=False)
    attn = next(m for m in model.modules() if isinstance(m, GroupedQueryAttention))
    for opt_name, opt in (("muon", muon), ("adamw", adamw)):
        groups = opt.param_groups
        def grp(param):
            for g in groups:
                if any(p is param for p in g["params"]):
                    return g
            raise AssertionError("parameter not in any group")

        for p in (attn.kv_conv.k_weight, attn.kv_conv.v_weight, attn.attn_gate.bias, model.model.embed_norm.weight):
            assert grp(p)["weight_decay"] == 0.0
            assert not grp(p).get("use_muon", False)
        gw = grp(attn.attn_gate.weight)
        assert gw["weight_decay"] > 0.0
        # elementwise W_g is a >=32-wide 2-D hidden matrix -> Muon; headwise W_g [num_heads, hidden] has a
        # dim < 32 so it falls to AdamW (with decay, like any 2-D weight)
        assert bool(gw.get("use_muon", False)) == (opt_name == "muon" and mode == "elementwise")


# ---------------------------------------------------------------------------
# train_lm flags
# ---------------------------------------------------------------------------
class _FakeTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def __len__(self) -> int:
        return 256


def _cli_cfg(*argv: str) -> OrreryConfig:
    args = train_lm.build_arg_parser().parse_args(["--preset", "tiny", *argv])
    return train_lm._build_config_from_args(args, _FakeTokenizer(), "off")


def test_train_lm_flags_reach_config_and_default_off():
    base = _cli_cfg()
    assert (base.attn_output_gate, base.kv_short_conv, base.embed_norm) == (False, 0, False)
    cfg = _cli_cfg("--attn-output-gate", "elementwise", "--kv-short-conv", "4", "--embed-norm")
    assert (cfg.attn_output_gate, cfg.kv_short_conv, cfg.embed_norm) == ("elementwise", 4, True)
    assert _cli_cfg("--attn-output-gate", "headwise").attn_output_gate == "headwise"
    with pytest.raises(SystemExit):
        _cli_cfg("--attn-output-gate", "bogus")
    only_conv = _cli_cfg("--kv-short-conv", "3")
    assert (only_conv.attn_output_gate, only_conv.kv_short_conv, only_conv.embed_norm) == (False, 3, False)
    with pytest.raises(ValueError, match="kv-short-conv"):
        _cli_cfg("--kv-short-conv", "1")


def test_train_lm_flags_refused_with_resume():
    args = train_lm.build_arg_parser().parse_args(["--resume", "latest", "--embed-norm"])
    with pytest.raises(ValueError, match="--embed-norm"):
        train_lm._refuse_overrides_with_resume(args)
    for flags, name in ((["--attn-output-gate", "headwise"], "--attn-output-gate"), (["--kv-short-conv", "4"], "--kv-short-conv")):
        args = train_lm.build_arg_parser().parse_args(["--resume", "latest", *flags])
        with pytest.raises(ValueError, match=name):
            train_lm._refuse_overrides_with_resume(args)


# ---------------------------------------------------------------------------
# export / grow
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("flag,match", [
    (dict(attn_output_gate="elementwise"), "attn_output_gate"),
    (dict(attn_output_gate="headwise"), "attn_output_gate"),
    (dict(kv_short_conv=4), "kv_short_conv"),
    (dict(embed_norm=True), "embed_norm"),
])
def test_export_gguf_refuses_features(tmp_path, flag, match):
    ckpt = tmp_path / "ckpt"
    build(num_prelude_layers=0, num_coda_layers=0, use_loop_cond=False, **flag).save_pretrained(ckpt)
    with pytest.raises(ValueError, match=match):
        export_orrery_to_gguf(ckpt, tmp_path / "out.gguf")


def test_grow_carries_new_params(tmp_path):
    src_dir, dst_dir = tmp_path / "src", tmp_path / "dst"
    src = build(attn_output_gate="headwise", kv_short_conv=4, embed_norm=True)
    randomise_new_params(src)
    src.save_pretrained(src_dir)
    grow_orrery(src_dir, dst_dir, num_recursions=2)
    dst = OrreryForCausalLM.from_pretrained(dst_dir)
    assert (dst.config.attn_output_gate, dst.config.kv_short_conv, dst.config.embed_norm) == ("headwise", 4, True)
    dst_sd = dst.state_dict()
    for name, p in src.state_dict().items():
        if any(m in name for m in NEW_KEY_MARKERS):
            assert torch.equal(p, dst_sd[name]), name


# ---------------------------------------------------------------------------
# review cycle 1 additions
# ---------------------------------------------------------------------------
def test_sdpa_inputs_have_unit_last_stride_with_kv_conv(monkeypatch):
    model = build(kv_short_conv=4)
    randomise_new_params(model)
    seen = []
    orig = GroupedQueryAttention._sdpa

    def spy(self, q, k, v, *a, **kw):
        seen.append((q.stride(-1), k.stride(-1), v.stride(-1)))
        return orig(self, q, k, v, *a, **kw)

    monkeypatch.setattr(GroupedQueryAttention, "_sdpa", spy)
    ids = ids_for(2, 9)
    logits_of(model, ids)
    _decode_logits(model, ids, prefill=4, chunk=1)
    assert seen and all(s == (1, 1, 1) for s in seen)


def test_fused_sdpa_backend_accepts_kv_conv_output():
    from torch.nn.attention import SDPBackend, sdpa_kernel

    ids = ids_for(2, 9)
    # Control: a model without the conv (contiguous K/V) must run under the forced flash kernel; only if the
    # control itself fails is flash unavailable here and the test skipped.
    control = build(attn_output_gate="headwise")
    try:
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            logits_of(control, ids)
    except RuntimeError as exc:
        pytest.skip(f"flash attention not usable on this CPU build (control failed): {exc}")
    # Decisive case: no skip path. A non-contiguous conv output makes flash refuse and this raises.
    model = build(kv_short_conv=4, attn_output_gate="headwise")
    randomise_new_params(model)
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
        out = logits_of(model, ids)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("feature", ["gate_elementwise", "gate_headwise", "kv_short_conv", "embed_norm", "all"])
def test_shared_weights_equal_for_same_seed(feature):
    off = build(seed=11)
    on = build(seed=11, **FEATURES[feature])
    on_sd = on.state_dict()
    shared = [k for k in off.state_dict() if k in on_sd]
    assert len(shared) == len(off.state_dict())
    for k in shared:
        assert torch.equal(off.state_dict()[k], on_sd[k]), k


def test_gradient_checkpointing_matches_plain():
    plain = build(seed=2, attn_output_gate="headwise", kv_short_conv=4, embed_norm=True)
    randomise_new_params(plain)
    ckpt = build(seed=2, attn_output_gate="headwise", kv_short_conv=4, embed_norm=True)
    ckpt.load_state_dict(plain.state_dict())
    ckpt.model.gradient_checkpointing = True
    plain.train()
    ckpt.train()
    ids = ids_for(2, 10)
    losses, grads = [], []
    for m in (plain, ckpt):
        out = m(input_ids=ids, labels=ids)
        out.loss.backward()
        losses.append(out.loss.detach())
        grads.append({n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None})
    assert torch.allclose(losses[0], losses[1], atol=1e-6)
    assert set(grads[0]) == set(grads[1])
    assert any("kv_conv" in n for n in grads[0]) and any("attn_gate" in n for n in grads[0])
    for n in grads[0]:
        assert torch.allclose(grads[0][n], grads[1][n], atol=1e-5, rtol=1e-4), n


def test_bf16_autocast_forward_backward_finite_with_fp32_grads():
    model = build(seed=4, attn_output_gate="elementwise", kv_short_conv=4, embed_norm=True).train()
    randomise_new_params(model)
    ids = ids_for(2, 10)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(input_ids=ids, labels=ids)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    seen = 0
    for n, p in model.named_parameters():
        if any(m in n for m in NEW_KEY_MARKERS):
            assert p.grad is not None and p.grad.dtype == torch.float32, n
            assert torch.isfinite(p.grad).all(), n
            seen += 1
    assert seen > 0


def test_batched_left_padding_different_pad_lengths():
    model = build(kv_short_conv=4, attn_output_gate="headwise", num_recursions=1)
    randomise_new_params(model)
    lens = [9, 6, 4]
    seqs = [ids_for(1, n, seed=20 + n)[0] for n in lens]
    width = max(lens)
    padded = torch.stack([torch.cat([torch.full((width - len(s),), 9), s]) for s in seqs])
    mask = torch.stack([torch.cat([torch.zeros(width - len(s), dtype=torch.long), torch.ones(len(s), dtype=torch.long)]) for s in seqs])
    batched = logits_of(model, padded, attention_mask=mask)
    inc = _decode_logits(model, padded, prefill=width - 2, chunk=1, attention_mask=mask)
    for i, s in enumerate(seqs):
        ref = logits_of(model, s.unsqueeze(0))
        pad = width - len(s)
        assert torch.allclose(batched[i:i + 1, pad:], ref, atol=2e-5, rtol=2e-5), i
        assert torch.allclose(inc[i:i + 1, pad:], ref, atol=2e-5, rtol=2e-5), i


def test_features_refused_without_gqa_layers():
    with pytest.raises(ValueError, match="gqa"):
        make_cfg(attn_output_gate="headwise", num_prelude_layers=0, num_coda_layers=0, num_trunk_layers=2,
                 prelude_layer_types=[], coda_layer_types=[], trunk_layer_types=["deltanet", "deltanet"],
                 deltanet_heads=4, deltanet_head_dim=16)
    with pytest.raises(ValueError, match="gqa"):
        make_cfg(kv_short_conv=4, num_prelude_layers=0, num_coda_layers=0, num_trunk_layers=1,
                 prelude_layer_types=[], coda_layer_types=[], trunk_layer_types=["deltanet"],
                 deltanet_heads=4, deltanet_head_dim=16)
    with pytest.raises(ValueError, match="gqa"):
        _cli_cfg("--trunk-types", "deltanet,deltanet", "--attn-output-gate", "headwise")
    # embed_norm alone does not need gqa
    make_cfg(embed_norm=True, num_prelude_layers=0, num_coda_layers=0, num_trunk_layers=1,
             prelude_layer_types=[], coda_layer_types=[], trunk_layer_types=["deltanet"],
             deltanet_heads=4, deltanet_head_dim=16)


def test_fp8_filter_excludes_attn_gate():
    big = train_lm.torch.nn.Linear(1024, 1024)
    assert train_lm._fp8_module_filter(big, "model.trunk.0.mixer.q_proj")
    assert not train_lm._fp8_module_filter(big, "model.trunk.0.mixer.attn_gate")


def test_from_pretrained_kwarg_overrides_are_normalised(tmp_path):
    ckpt = tmp_path / "off"
    build(seed=1).save_pretrained(ckpt)
    # unknown kwargs reach the config as plain attributes after __init__; the model must still agree with itself
    model = OrreryForCausalLM.from_pretrained(ckpt, attn_output_gate=True).eval()
    attn = next(m for m in model.modules() if isinstance(m, GroupedQueryAttention))
    assert attn.attn_gate_mode == "elementwise"
    assert attn.attn_gate.weight.shape == (attn.num_heads * attn.head_dim, attn.hidden_size)
    logits_of(model, ids_for(1, 5))  # no shape crash on the first forward
    with pytest.raises(ValueError, match="attn_output_gate"):
        OrreryForCausalLM.from_pretrained(ckpt, attn_output_gate="channelwise")
    with pytest.raises(ValueError, match="kv_short_conv"):
        OrreryForCausalLM.from_pretrained(ckpt, kv_short_conv=1)


def test_config_attribute_set_after_init_is_normalised():
    cfg = make_cfg()
    cfg.attn_output_gate = True
    torch.manual_seed(0)
    model = OrreryForCausalLM(cfg).eval()
    attn = next(m for m in model.modules() if isinstance(m, GroupedQueryAttention))
    assert attn.attn_gate_mode == "elementwise"
    logits_of(model, ids_for(1, 5))
    bad = make_cfg()
    bad.kv_short_conv = 1
    with pytest.raises(ValueError, match="kv_short_conv"):
        OrreryForCausalLM(bad)
