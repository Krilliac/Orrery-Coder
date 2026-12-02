"""Regression tests for the 2026-11-28 architecture inspection findings.

Every test here failed on the baseline snapshot unless its docstring says otherwise.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import orrery.modeling_orrery as modeling
from orrery.configuration_orrery import OrreryConfig
from orrery.grow_model import grow_orrery
from orrery.merge_experts import merge_experts
from orrery.modeling_orrery import (
    FlexOlmoMoEFFN,
    GatedDeltaNetAttention,
    OrreryForCausalLM,
    RotaryEmbedding,
)


def tiny_cfg(**overrides) -> OrreryConfig:
    base = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_prelude_layers=0,
        num_trunk_layers=3,
        num_coda_layers=0,
        num_recursions=1,
        max_recursions=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        deltanet_heads=4,
        deltanet_head_dim=16,
        deltanet_chunk_size=8,
        use_engram=False,
        num_experts=1,
        max_position_embeddings=64,
    )
    base.update(overrides)
    return OrreryConfig(**base)


def hybrid_cfg(**overrides) -> OrreryConfig:
    """Recursive DeltaNet + GQA + Engram config (exercises every cache field)."""
    base = dict(
        num_prelude_layers=1,
        num_trunk_layers=2,
        num_coda_layers=1,
        num_recursions=2,
        max_recursions=4,
        prelude_layer_types=["deltanet"],
        trunk_layer_types=["deltanet", "gqa"],
        coda_layer_types=["gqa"],
        loop_lora_rank=4,
        use_engram=True,
        engram_num_buckets=256,
        engram_dim=32,
        engram_num_heads=4,
    )
    base.update(overrides)
    return tiny_cfg(**base)


def _cache_kw(cache) -> dict:
    return {"cache": cache} if modeling._USE_CACHE_FIELD else {"past_key_values": cache}


# ---------------------------------------------------------------------------
# 1. DeltaNet native chunk solver
# ---------------------------------------------------------------------------


def _correlated_gdn_inputs(bsz=2, heads=2, seq_len=128, dim=32, cos=0.9, beta_bias=3.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    shared = F.normalize(torch.randn(bsz, heads, 1, dim, generator=g), dim=-1)
    noise = F.normalize(torch.randn(bsz, heads, seq_len, dim, generator=g), dim=-1)
    # <k_i, k_j> ~= cos for i != j: shared direction carries `cos` of the squared norm
    k = F.normalize(math.sqrt(cos) * shared + math.sqrt(1.0 - cos) * noise, dim=-1)
    q = F.normalize(torch.randn(bsz, heads, seq_len, dim, generator=g), dim=-1)
    v = torch.randn(bsz, heads, seq_len, dim, generator=g)
    beta = torch.sigmoid(beta_bias + 0.1 * torch.randn(bsz, heads, seq_len, generator=g))
    log_alpha = -0.02 * torch.rand(bsz, heads, seq_len, generator=g)
    return q, k, v, log_alpha, beta


def test_deltanet_native_chunk_solver_stable_with_correlated_keys():
    """Native chunkwise (chunk 64, T=128) must match the step recurrence for cos~0.9 keys and beta~0.95."""
    cfg = tiny_cfg(deltanet_heads=2, deltanet_head_dim=32, deltanet_chunk_size=64)
    layer = GatedDeltaNetAttention(cfg).eval()
    q, k, v, log_alpha, beta = _correlated_gdn_inputs()
    pair_cos = torch.einsum("bhid,bhjd->bhij", k, k)
    off_diag = pair_cos[~torch.eye(k.shape[2], dtype=torch.bool).expand_as(pair_cos)]
    assert 0.85 < off_diag.mean().item() < 0.95
    assert 0.93 < beta.mean().item() < 0.97

    with torch.no_grad():
        o_ref, s_ref = layer._step_recurrent(q, k, v, torch.exp(log_alpha), beta, None)
        o_chk, s_chk = layer._chunkwise_parallel(q, k, v, log_alpha, beta, None)
    assert torch.isfinite(o_chk).all() and torch.isfinite(s_chk).all()
    out_err = (o_chk - o_ref).abs().max().item()
    state_err = (s_chk - s_ref).abs().max().item()
    assert out_err < 1e-3, f"chunkwise output error {out_err}"
    assert state_err < 1e-3, f"chunkwise state error {state_err}"


def test_deltanet_native_chunk_solver_gradients_match_recurrent():
    """Backward through the triangular solve must agree with backward through the recurrence."""
    cfg = tiny_cfg(deltanet_heads=2, deltanet_head_dim=32, deltanet_chunk_size=64)
    layer = GatedDeltaNetAttention(cfg)
    q, k, v, log_alpha, beta = _correlated_gdn_inputs(seq_len=96)
    grads = []
    for fn in ("rec", "chunk"):
        kk = k.clone().requires_grad_(True)
        vv = v.clone().requires_grad_(True)
        if fn == "rec":
            o, _ = layer._step_recurrent(q, kk, vv, torch.exp(log_alpha), beta, None)
        else:
            o, _ = layer._chunkwise_parallel(q, kk, vv, log_alpha, beta, None)
        o.pow(2).mean().backward()
        grads.append((kk.grad, vv.grad))
    for g_rec, g_chk in zip(grads[0], grads[1]):
        assert torch.isfinite(g_chk).all()
        assert (g_rec - g_chk).abs().max().item() < 1e-3 * max(1.0, g_rec.abs().max().item())


# ---------------------------------------------------------------------------
# 2. Engram touched-bucket leak
# ---------------------------------------------------------------------------


def test_engram_frozen_table_records_no_touched_buckets():
    """A frozen CPU table has no sparse optimizer group to drain the list, so nothing may be recorded."""
    torch.manual_seed(0)
    model = OrreryForCausalLM(hybrid_cfg(engram_device="cpu")).train()
    engram = model.model.engram
    engram.table.weight.requires_grad_(False)
    ids = torch.randint(3, 120, (2, 12))
    mask = torch.ones_like(ids)
    for step in range(20):
        model.zero_grad(set_to_none=True)
        kwargs = {"attention_mask": mask} if step % 2 else {}
        model(input_ids=ids, labels=ids, **kwargs).loss.backward()
    assert len(engram._touched_bucket_chunks) == 0
    assert engram.pop_touched_buckets() is None


def test_engram_trainable_table_still_records_touched_buckets():
    """Passes on baseline: the sparse row-only optimizer path must keep its bucket list."""
    torch.manual_seed(0)
    model = OrreryForCausalLM(hybrid_cfg(engram_device="cpu")).train()
    ids = torch.randint(3, 120, (2, 12))
    model(input_ids=ids, labels=ids).loss.backward()
    touched = model.model.engram.pop_touched_buckets()
    assert touched is not None and touched.numel() > 0
    assert len(model.model.engram._touched_bucket_chunks) == 0


# ---------------------------------------------------------------------------
# 3. MoE aux loss accounting
# ---------------------------------------------------------------------------


def _moe_cfg(**overrides) -> OrreryConfig:
    base = dict(num_trunk_layers=4, num_experts=4, num_experts_per_tok=2, router_aux_loss_coef=0.05)
    base.update(overrides)
    return tiny_cfg(**base)


def test_moe_aux_loss_is_mean_over_moe_layers():
    torch.manual_seed(1)
    model = OrreryForCausalLM(_moe_cfg())
    per_layer: list[torch.Tensor] = []
    hooks = [
        m.register_forward_hook(lambda _m, _inp, out: per_layer.append(out[1].detach()))
        for m in model.modules()
        if isinstance(m, FlexOlmoMoEFFN)
    ]
    ids = torch.randint(3, 120, (2, 16))
    out = model(input_ids=ids, labels=ids)
    for h in hooks:
        h.remove()
    assert len(per_layer) == 4
    expected = torch.stack(per_layer).mean()
    assert torch.allclose(out.aux_loss, expected, atol=1e-7, rtol=1e-6), (
        f"aux_loss={out.aux_loss.item()} vs mean over layers={expected.item()} (sum={torch.stack(per_layer).sum().item()})"
    )


def test_moe_aux_loss_not_added_when_router_frozen():
    torch.manual_seed(2)
    model = OrreryForCausalLM(_moe_cfg())
    ids = torch.randint(3, 120, (2, 16))

    out_live = model(input_ids=ids, labels=ids)
    assert out_live.aux_loss is not None and out_live.aux_loss.item() > 0.0
    assert torch.allclose(out_live.loss, out_live.ce_loss + out_live.aux_loss, atol=1e-6)

    model.freeze_for_expert(0, train_router=False, offload_inactive_experts=False)
    out_frozen = model(input_ids=ids, labels=ids)
    assert out_frozen.aux_loss is not None, "aux_loss stays available for logging"
    assert torch.equal(out_frozen.loss, out_frozen.ce_loss), (
        f"frozen-router loss {out_frozen.loss.item()} != ce_loss {out_frozen.ce_loss.item()}"
    )

    model.freeze_for_expert(0, train_router=True, offload_inactive_experts=False)
    out_router = model(input_ids=ids, labels=ids)
    assert torch.allclose(out_router.loss, out_router.ce_loss + out_router.aux_loss, atol=1e-6)


def test_moe_ce_loss_is_pure_cross_entropy():
    """Passes on baseline: `ce_loss` already existed; this pins its name and meaning."""
    torch.manual_seed(3)
    model = OrreryForCausalLM(_moe_cfg(mtp_steps=1))
    ids = torch.randint(3, 120, (2, 16))
    out = model(input_ids=ids, labels=ids, return_logits=True)
    exact = F.cross_entropy(out.logits[:, :-1].float().reshape(-1, 128), ids[:, 1:].reshape(-1))
    assert torch.allclose(out.ce_loss, exact, atol=1e-6)
    assert out.loss.item() > out.ce_loss.item()


def test_moe_aux_statistics_exclude_padded_positions():
    torch.manual_seed(4)
    model = OrreryForCausalLM(_moe_cfg()).eval()
    ids = torch.randint(3, 120, (1, 10))
    padded_a = torch.cat([ids, torch.full((1, 6), 5)], dim=1)
    padded_b = torch.cat([ids, torch.randint(3, 120, (1, 6))], dim=1)
    mask = torch.cat([torch.ones(1, 10, dtype=torch.long), torch.zeros(1, 6, dtype=torch.long)], dim=1)
    with torch.no_grad():
        aux_ref = model(input_ids=ids).aux_loss
        aux_a = model(input_ids=padded_a, attention_mask=mask).aux_loss
        aux_b = model(input_ids=padded_b, attention_mask=mask).aux_loss
    assert torch.allclose(aux_a, aux_b, atol=1e-7), "aux loss depends on the content of padded positions"
    assert torch.allclose(aux_a, aux_ref, atol=1e-6), (
        f"padded aux {aux_a.item()} != unpadded aux {aux_ref.item()}"
    )


# ---------------------------------------------------------------------------
# 4. generate / cache
# ---------------------------------------------------------------------------


def _manual_greedy(model, ids, mask, steps):
    ids = ids.clone()
    mask = None if mask is None else mask.clone()
    with torch.no_grad():
        for _ in range(steps):
            logits = model(input_ids=ids, attention_mask=mask).logits[:, -1, :]
            nxt = logits.argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
            if mask is not None:
                mask = torch.cat([mask, mask.new_ones(mask.shape[0], 1)], dim=1)
    return ids


def _gen_model(seed=5):
    torch.manual_seed(seed)
    model = OrreryForCausalLM(hybrid_cfg()).eval()
    # Never stop early: the comparison needs all new tokens from both paths.
    model.generation_config.eos_token_id = None
    return model


def test_generate_greedy_matches_full_recompute_single_prompt():
    """Passes on baseline (plain generate only ever needs the last token); kept as the reference case."""
    model = _gen_model()
    prompt = torch.randint(3, 120, (1, 9))
    expected = _manual_greedy(model, prompt, None, 8)
    with torch.no_grad():
        gen = model.generate(input_ids=prompt, do_sample=False, max_new_tokens=8, pad_token_id=0)
    assert torch.equal(gen, expected)


def test_generate_greedy_matches_full_recompute_left_padded_batch():
    """Passes on baseline; guards the mask/position handling of the cached decode path."""
    model = _gen_model(seed=6)
    ids = torch.randint(3, 120, (2, 11))
    mask = torch.ones_like(ids)
    ids[1, :4] = 0
    mask[1, :4] = 0
    expected = _manual_greedy(model, ids, mask, 8)
    with torch.no_grad():
        gen = model.generate(
            input_ids=ids, attention_mask=mask, do_sample=False, max_new_tokens=8, pad_token_id=0
        )
    assert torch.equal(gen, expected)


def test_generate_with_prefix_cache_consumes_all_new_tokens():
    """A user prefix cache plus three uncached prompt tokens: all three must reach the model."""
    model = _gen_model(seed=7)
    full = torch.randint(3, 120, (1, 9))
    expected = _manual_greedy(model, full, None, 8)
    with torch.no_grad():
        prefix_out = model(input_ids=full[:, :6], use_cache=True)
        cache = prefix_out.past_key_values
        assert cache.get_seq_length() == 6
        gen = model.generate(
            input_ids=full, do_sample=False, max_new_tokens=8, pad_token_id=0, **_cache_kw(cache)
        )
    assert torch.equal(gen, expected)


def test_prepare_inputs_slices_by_cache_length():
    model = _gen_model(seed=8)
    full = torch.randint(3, 120, (2, 9))
    with torch.no_grad():
        cache = model(input_ids=full[:, :6], use_cache=True).past_key_values
    prepared = model.prepare_inputs_for_generation(full, **_cache_kw(cache))
    assert torch.equal(prepared["input_ids"], full[:, 6:])

    # Only the new tokens passed, with the attention mask covering prefix + new tokens
    mask = torch.ones(2, 9, dtype=torch.long)
    prepared = model.prepare_inputs_for_generation(full[:, 6:], attention_mask=mask, **_cache_kw(cache))
    assert torch.equal(prepared["input_ids"], full[:, 6:])

    # Nothing new to feed: fail instead of silently replaying the last token
    with pytest.raises(ValueError, match="no new tokens"):
        model.prepare_inputs_for_generation(full[:, :6], **_cache_kw(cache))


def test_recursion_slot_mismatch_between_prefill_and_decode_raises():
    model = _gen_model(seed=9)
    ids = torch.randint(3, 120, (1, 8))
    with torch.no_grad():
        cache = model(input_ids=ids[:, :7], use_cache=True, num_recursions=3).past_key_values
        with pytest.raises(ValueError, match="num_recursions"):
            model(input_ids=ids[:, 7:], past_key_values=cache, use_cache=True, num_recursions=2)
        # Same recursion count keeps working
        out = model(input_ids=ids[:, 7:], past_key_values=cache, use_cache=True, num_recursions=3)
    assert torch.isfinite(out.logits).all()


def test_inputs_embeds_with_engram_raises():
    model = _gen_model(seed=10)
    ids = torch.randint(3, 120, (1, 8))
    embeds = model.get_input_embeddings()(ids)
    with pytest.raises(ValueError, match="Engram"):
        model(inputs_embeds=embeds)
    # Engram-free models still accept inputs_embeds
    torch.manual_seed(10)
    plain = OrreryForCausalLM(tiny_cfg()).eval()
    with torch.no_grad():
        a = plain(input_ids=ids).logits
        b = plain(inputs_embeds=plain.get_input_embeddings()(ids)).logits
    assert torch.equal(a, b)


# ---------------------------------------------------------------------------
# 5. Residual output projection init
# ---------------------------------------------------------------------------


def _residual_and_other_stds(model):
    res, other = [], []
    for name, p in model.named_parameters():
        if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
            res.append(p.detach().float().std().item())
        elif name.endswith(("q_proj.weight", "gate_proj.weight", "up_proj.weight", "qkv_proj.weight")):
            other.append(p.detach().float().std().item())
    return res, other


def test_residual_init_scaled_is_default_and_uniform_is_opt_in():
    wide = dict(
        hidden_size=256,
        intermediate_size=512,
        num_prelude_layers=1,
        num_trunk_layers=6,
        num_coda_layers=1,
        prelude_layer_types=["deltanet"],
        trunk_layer_types=["deltanet", "gqa"] * 3,
        coda_layer_types=["gqa"],
        deltanet_head_dim=64,
        num_experts=3,
        num_experts_per_tok=2,
        mtp_steps=1,
    )
    assert tiny_cfg().residual_init == "scaled"

    torch.manual_seed(11)
    cfg = tiny_cfg(**wide)
    res, other = _residual_and_other_stds(OrreryForCausalLM(cfg))
    target = cfg.initializer_range / math.sqrt(2 * 8)
    assert len(res) >= 8 * 5 and len(other) > 0
    for s in res:
        assert abs(s - target) < 0.1 * target, f"residual projection std {s} vs scaled target {target}"
    for s in other:
        assert abs(s - cfg.initializer_range) < 0.1 * cfg.initializer_range

    torch.manual_seed(11)
    cfg_u = tiny_cfg(residual_init="uniform", **wide)
    res_u, _ = _residual_and_other_stds(OrreryForCausalLM(cfg_u))
    for s in res_u:
        assert abs(s - cfg_u.initializer_range) < 0.1 * cfg_u.initializer_range

    with pytest.raises(ValueError, match="residual_init"):
        tiny_cfg(residual_init="zero")


def test_special_inits_survive_double_post_init():
    """Passes on baseline: the re-apply block must keep working alongside the scaled init."""
    cfg = hybrid_cfg(
        use_prelude_injection=True, use_mor_gating=True, deltanet_decay_mode="logsigmoid"
    )
    model = OrreryForCausalLM(cfg)
    gdn = model.model.prelude[0].mixer
    assert torch.all(gdn.alpha_proj.bias == 2.2) and torch.all(gdn.beta_proj.bias == -1.0)
    assert torch.all(model.model.inject_gate.weight == 0) and torch.all(model.model.inject_gate.bias == -1.0)
    assert torch.all(model.model.mor_router.weight == 0) and torch.all(model.model.mor_router.bias == 1.5)
    assert model.model.engram.gate_bias.item() == -1.5
    assert model.lm_head.weight is model.model.embed_tokens.weight

    gdn2 = OrreryForCausalLM(hybrid_cfg()).model.prelude[0].mixer
    assert gdn2.A_log.min().item() < gdn2.A_log.max().item()
    assert torch.all(gdn2.beta_proj.bias == 0)


def test_saved_config_without_residual_init_still_loads(tmp_path: Path):
    """Old checkpoints have no `residual_init` key; loading them must not change their weights."""
    torch.manual_seed(12)
    model = OrreryForCausalLM(tiny_cfg(residual_init="uniform")).eval()
    model.save_pretrained(tmp_path, safe_serialization=True)
    import json

    cfg_path = tmp_path / "config.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw.pop("residual_init", None)
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    loaded = OrreryForCausalLM.from_pretrained(tmp_path).eval()
    for (n1, p1), (_, p2) in zip(model.named_parameters(), loaded.named_parameters()):
        assert torch.equal(p1, p2), n1


# ---------------------------------------------------------------------------
# 6. grow_model fail-closed
# ---------------------------------------------------------------------------


def _save(cfg: OrreryConfig, path: Path, seed=13) -> OrreryForCausalLM:
    torch.manual_seed(seed)
    model = OrreryForCausalLM(cfg).eval()
    model.save_pretrained(path, safe_serialization=True)
    return model


def test_grow_accounts_for_every_destination_tensor(tmp_path: Path):
    src = _save(tiny_cfg(), tmp_path / "src")
    info = grow_orrery(
        tmp_path / "src",
        tmp_path / "dst",
        num_experts=3,
        num_experts_per_tok=2,
        enable_engram=True,
        engram_num_buckets=256,
        engram_dim=32,
        engram_num_heads=4,
    )
    dst = OrreryForCausalLM.from_pretrained(tmp_path / "dst").eval()
    acct = info["accounting"]
    names = set(dst.state_dict().keys())
    classified = set()
    for bucket in ("copied", "upcycled", "zero_init", "fresh_init"):
        assert not (classified & set(acct[bucket])), f"{bucket} overlaps another class"
        classified |= set(acct[bucket])
    assert classified == names

    expected_zero = {f"model.trunk.{i}.ffn.experts.{e}.down_proj.weight" for i in range(3) for e in range(3)}
    expected_zero |= {"model.engram.val_proj.weight", "model.engram.short_conv.conv.bias"}
    assert set(acct["zero_init"]) == expected_zero
    assert set(info["zero_init_tensors"]) == expected_zero
    sd = dst.state_dict()
    for name in expected_zero:
        assert torch.count_nonzero(sd[name]).item() == 0, name
    assert all(".ffn.router." in n or n.startswith("model.engram.") for n in acct["fresh_init"])

    x = torch.randint(3, 120, (2, 12))
    with torch.no_grad():
        assert torch.equal(src(input_ids=x).logits, dst(input_ids=x).logits)


def test_grow_refuses_unaccounted_expert_growth(tmp_path: Path):
    _save(tiny_cfg(num_experts=2, num_experts_per_tok=1), tmp_path / "src")
    with pytest.raises(ValueError, match="not accounted"):
        grow_orrery(tmp_path / "src", tmp_path / "dst", num_experts=4)
    assert not (tmp_path / "dst" / "config.json").exists()


def test_grow_refuses_engram_dim_change_and_non_multiple_buckets(tmp_path: Path):
    eng = dict(use_engram=True, engram_num_buckets=256, engram_dim=32, engram_num_heads=4)
    _save(tiny_cfg(**eng), tmp_path / "src")
    with pytest.raises(ValueError, match="engram_dim"):
        grow_orrery(tmp_path / "src", tmp_path / "d1", engram_dim=64)
    with pytest.raises(ValueError, match="integer multiple"):
        grow_orrery(tmp_path / "src", tmp_path / "d2", engram_num_buckets=384)
    with pytest.raises(ValueError, match="integer multiple"):
        grow_orrery(tmp_path / "src", tmp_path / "d3", engram_num_buckets=128)
    for d in ("d1", "d2", "d3"):
        assert not (tmp_path / d / "config.json").exists()


def test_grow_recursion_adapters_are_lossless_at_old_depth(tmp_path: Path):
    """Growing max_recursions keeps the old loops, starts new loops neutral, and is accounted as upcycled."""
    cfg = hybrid_cfg(num_recursions=2, max_recursions=2)
    src = _save(cfg, tmp_path / "src")
    with torch.no_grad():
        for p in (src.model.loop_cond.gamma, src.model.loop_cond.beta, src.model.loop_cond.lora_b):
            p.normal_(std=0.05)
    src.save_pretrained(tmp_path / "src", safe_serialization=True)
    info = grow_orrery(tmp_path / "src", tmp_path / "dst", num_recursions=4)
    dst = OrreryForCausalLM.from_pretrained(tmp_path / "dst").eval()
    assert dst.config.max_recursions == 4
    assert "model.loop_cond.gamma" in info["accounting"]["upcycled"]
    x = torch.randint(3, 120, (2, 12))
    with torch.no_grad():
        assert torch.equal(src(input_ids=x, num_recursions=2).logits, dst(input_ids=x, num_recursions=2).logits)
    assert torch.count_nonzero(dst.model.loop_cond.gamma[2:]).item() == 0
    assert torch.count_nonzero(dst.model.loop_cond.lora_b[2:]).item() == 0


# ---------------------------------------------------------------------------
# 7. merge_experts shared-core check
# ---------------------------------------------------------------------------


def test_merge_refuses_branches_with_a_different_core(tmp_path: Path):
    base = _save(tiny_cfg(num_experts=2, num_experts_per_tok=1), tmp_path / "base")
    good = OrreryForCausalLM.from_pretrained(tmp_path / "base")
    with torch.no_grad():
        good.model.trunk[0].ffn.experts[0].down_proj.weight.add_(0.5)
    good.save_pretrained(tmp_path / "good", safe_serialization=True)

    bad = OrreryForCausalLM.from_pretrained(tmp_path / "base")
    with torch.no_grad():
        bad.model.trunk[0].ffn.experts[1].down_proj.weight.sub_(0.5)
        bad.model.trunk[1].mixer.q_proj.weight.add_(1e-3)
    bad.save_pretrained(tmp_path / "bad", safe_serialization=True)

    with pytest.raises(ValueError, match="model.trunk.1.mixer.q_proj.weight"):
        merge_experts(tmp_path / "base", [(0, tmp_path / "good"), (1, tmp_path / "bad")], tmp_path / "out")
    assert not (tmp_path / "out" / "model.safetensors").exists()

    info = merge_experts(tmp_path / "base", [(0, tmp_path / "good")], tmp_path / "ok")
    merged = OrreryForCausalLM.from_pretrained(tmp_path / "ok")
    assert info["merged_experts"] == 1
    assert torch.equal(
        merged.model.trunk[0].ffn.experts[0].down_proj.weight,
        good.model.trunk[0].ffn.experts[0].down_proj.weight,
    )
    assert torch.equal(merged.model.trunk[1].mixer.q_proj.weight, base.model.trunk[1].mixer.q_proj.weight)


# ---------------------------------------------------------------------------
# 8. Active parameters per token
# ---------------------------------------------------------------------------


def test_parameter_summary_reports_active_params_per_token():
    cfg = tiny_cfg(
        num_experts=5,
        num_experts_per_tok=2,
        use_engram=True,
        engram_num_buckets=512,
        engram_dim=32,
        engram_num_heads=4,
    )
    model = OrreryForCausalLM(cfg)
    summary = model.parameter_summary()
    expert = sum(p.numel() for p in model.model.trunk[0].ffn.experts[0].parameters())
    table = model.model.engram.table.weight.numel()
    expected = summary["total_params"] - 3 * (5 - 2) * expert - table + 4 * 8
    assert summary["active_params_per_token"] == expected

    dense = OrreryForCausalLM(tiny_cfg()).parameter_summary()
    assert dense["active_params_per_token"] == dense["total_params"]


# ---------------------------------------------------------------------------
# 9. Fused loss path on CUDA
# ---------------------------------------------------------------------------


def test_fused_cuda_loss_matches_materialised_ce(monkeypatch):
    """Passes on baseline: first comparison of the real GPU training loss against exact CE."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available: the FLA fused loss path only runs on CUDA")
    if modeling._FLA_FLCE is None:
        pytest.skip("flash-linear-attention not installed: no fused loss path to compare")

    calls = []
    real_flce = modeling._FLA_FLCE

    def _spy_ctor(*args, **kwargs):
        fn = real_flce(*args, **kwargs)
        calls.append(kwargs.get("logit_softcapping"))
        return fn

    monkeypatch.setattr(modeling, "_FLA_FLCE", _spy_ctor)
    monkeypatch.setattr(modeling, "_FLCE_CACHE", {})

    torch.manual_seed(14)
    cfg = tiny_cfg(use_chunked_ce=True, logit_softcap=30.0, hidden_size=128, intermediate_size=256)
    model = OrreryForCausalLM(cfg).cuda()
    with torch.no_grad():
        # Push logits into the range where the tanh softcap is strongly non-linear
        model.model.embed_tokens.weight.mul_(60.0)
    ids = torch.randint(3, 120, (4, 65), device="cuda")
    labels = ids.clone()
    labels[0, :9] = -100
    labels[3, 40:] = -100

    out_fused = model(input_ids=ids, labels=labels)
    assert calls == [30.0], "fused FLA loss path was not taken"
    assert out_fused.logits is None

    out_exact = model(input_ids=ids, labels=labels, return_logits=True)
    with torch.no_grad():
        raw = model.lm_head(model.model(input_ids=ids).last_hidden_state)
    assert raw.abs().max().item() > 30.0, "softcap is not exercised by this input"
    exact = F.cross_entropy(
        out_exact.logits[:, :-1].float().reshape(-1, cfg.vocab_size), labels[:, 1:].reshape(-1), ignore_index=-100
    )
    assert torch.allclose(out_exact.ce_loss, exact, atol=1e-6)
    diff = (out_fused.ce_loss.float() - exact).abs().item()
    assert diff < 1e-3, f"fused loss {out_fused.ce_loss.item()} vs exact CE {exact.item()} (diff {diff})"

    out_fused.loss.backward()
    g_fused = model.model.embed_tokens.weight.grad.clone()
    model.zero_grad(set_to_none=True)
    out_exact.loss.backward()
    g_exact = model.model.embed_tokens.weight.grad
    assert (g_fused - g_exact).abs().max().item() < 1e-3 * max(1.0, g_exact.abs().max().item())


def test_fused_cuda_loss_all_ignored_batch_is_finite_zero():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available: the FLA fused loss path only runs on CUDA")
    if modeling._FLA_FLCE is None:
        pytest.skip("flash-linear-attention not installed: no fused loss path to compare")
    torch.manual_seed(15)
    model = OrreryForCausalLM(tiny_cfg(use_chunked_ce=True, logit_softcap=30.0)).cuda()
    ids = torch.randint(3, 120, (4, 33), device="cuda")
    out = model(input_ids=ids, labels=torch.full_like(ids, -100))
    assert torch.isfinite(out.ce_loss) and out.ce_loss.item() == 0.0
    out.loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


# ---------------------------------------------------------------------------
# 10. RoPE explicit position_ids without a device sync
# ---------------------------------------------------------------------------


def test_rope_explicit_position_ids_need_no_item_sync(monkeypatch):
    rope = RotaryEmbedding(head_dim=16, max_position_embeddings=32, theta=10000.0)
    pos = torch.tensor([[0, 1, 2, 0, 1], [10, 20, 75, 76, 3]], dtype=torch.long)
    cos_cached, sin_cached = rope(pos, dtype=torch.float32, max_pos=76)

    fresh = RotaryEmbedding(head_dim=16, max_position_embeddings=32, theta=10000.0)

    def _forbid_item(self):
        raise AssertionError("Tensor.item() device sync on explicit position_ids")

    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
    cos, sin = fresh(pos, dtype=torch.float32)
    monkeypatch.undo()
    assert torch.equal(cos, cos_cached) and torch.equal(sin, sin_cached)
    assert fresh._cos_cache is None, "explicit position_ids must not mutate the RoPE cache"


# ---------------------------------------------------------------------------
# 11. Deep audit regressions (beam reorder_cache, read-only cache, inputs_embeds,
#     all-ignored CE, grow_model dtype/CLI, merge_experts lm_head/coverage, CUDA FLA/compile)
# ---------------------------------------------------------------------------


def test_beam_search_reorders_orrery_cache_and_cache_api_is_accurate():
    """OrreryCache.reorder_cache must actually permute all states; is_croppable/batch_size/reset must not lie."""
    for label, cfg in [
        ("gqa", tiny_cfg(vocab_size=32, num_trunk_layers=2)),
        ("hybrid", hybrid_cfg(vocab_size=32)),
    ]:
        torch.manual_seed(20)
        model = OrreryForCausalLM(cfg).eval()
        model.generation_config.eos_token_id = None
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "weight" in name and p.ndim == 2:
                    p.mul_(4.0)
        prompt = torch.randint(3, 30, (1, 5))
        with torch.no_grad():
            out_c = model.generate(
                input_ids=prompt,
                num_beams=4,
                num_return_sequences=4,
                do_sample=False,
                max_new_tokens=8,
                use_cache=True,
                pad_token_id=0,
                return_dict_in_generate=True,
                output_scores=True,
            )
            out_n = model.generate(
                input_ids=prompt,
                num_beams=4,
                num_return_sequences=4,
                do_sample=False,
                max_new_tokens=8,
                use_cache=False,
                pad_token_id=0,
                return_dict_in_generate=True,
                output_scores=True,
            )
        assert torch.equal(out_c.sequences, out_n.sequences), f"{label} beam sequences diverged"
        score_diff = (out_c.sequences_scores - out_n.sequences_scores).abs().max().item()
        assert score_diff < 1e-4, f"{label} beam score diff {score_diff} (cache was not reordered)"

        cache = out_c.past_key_values
        assert cache.batch_size == 4
        assert cache.is_croppable is (label == "gqa")
        cache.reset()
        assert cache.get_seq_length() == 0
        assert cache.batch_size == -1
        assert len(cache) == 0


def test_gqa_read_only_prefix_cache_with_use_cache_false():
    """Passing a populated OrreryCache with use_cache=False must read KV/recurrent states without mutating it."""
    from transformers.cache_utils import DynamicCache

    for cfg in (tiny_cfg(num_trunk_layers=2), hybrid_cfg()):
        torch.manual_seed(21)
        model = OrreryForCausalLM(cfg).eval()
        ids = torch.randint(3, 120, (2, 10))
        mask = torch.ones_like(ids)
        mask[1, :3] = 0
        with torch.no_grad():
            full_plain = model(input_ids=ids).logits
            full_masked = model(input_ids=ids, attention_mask=mask).logits

            c_plain = model(input_ids=ids[:, :7], use_cache=True).past_key_values
            out_plain = model(input_ids=ids[:, 7:], past_key_values=c_plain, use_cache=False).logits
            assert c_plain.get_seq_length() == 7, "use_cache=False must not mutate cache length"
            assert torch.allclose(out_plain, full_plain[:, 7:], atol=1e-4, rtol=1e-4)

            c_masked = model(input_ids=ids[:, :7], attention_mask=mask[:, :7], use_cache=True).past_key_values
            out_masked = model(
                input_ids=ids[:, 7:], attention_mask=mask, past_key_values=c_masked, use_cache=False
            ).logits
            assert c_masked.get_seq_length() == 7
            assert torch.allclose(out_masked, full_masked[:, 7:], atol=1e-4, rtol=1e-4)

    # Empty DynamicCache upgrades to OrreryCache cleanly; non-empty non-OrreryCache raises TypeError
    plain = OrreryForCausalLM(tiny_cfg()).eval()
    ids = torch.randint(3, 120, (1, 6))
    with torch.no_grad():
        upgraded = plain(input_ids=ids, past_key_values=DynamicCache(), use_cache=True)
        assert isinstance(upgraded.past_key_values, modeling.OrreryCache)
        assert upgraded.past_key_values.get_seq_length() == 6

        non_empty = DynamicCache()
        non_empty.update(torch.zeros(1, 2, 3, 16), torch.zeros(1, 2, 3, 16), layer_idx=0)
        with pytest.raises(TypeError, match="OrreryCache"):
            plain(input_ids=ids[:, :1], past_key_values=non_empty, use_cache=True)


def test_generate_with_inputs_embeds_engram_guard_and_engram_free_parity():
    """generate(inputs_embeds=...) must raise our Engram error when enabled and work cleanly when disabled."""
    hyb = _gen_model(seed=22)
    prompt = torch.randint(3, 120, (1, 7))
    hyb_embeds = hyb.get_input_embeddings()(prompt)
    with pytest.raises(ValueError, match="Engram"):
        hyb.generate(inputs_embeds=hyb_embeds, max_new_tokens=4, do_sample=False, pad_token_id=0)

    torch.manual_seed(22)
    plain = OrreryForCausalLM(tiny_cfg()).eval()
    plain.generation_config.eos_token_id = None
    embeds = plain.get_input_embeddings()(prompt)
    with torch.no_grad():
        gen_ids = plain.generate(input_ids=prompt, max_new_tokens=6, do_sample=False, pad_token_id=0)
        gen_emb = plain.generate(inputs_embeds=embeds, max_new_tokens=6, do_sample=False, pad_token_id=0)
    assert torch.equal(gen_emb, gen_ids[:, prompt.shape[1] :])


def test_materialized_and_chunked_ce_all_ignored_is_finite_zero_without_sync(monkeypatch):
    """All-(-100) labels must produce finite 0.0 loss and zero grads in materialized & chunked paths with no .item()."""
    torch.manual_seed(23)
    for use_chunked in (False, True):
        model = OrreryForCausalLM(tiny_cfg(use_chunked_ce=use_chunked, logit_softcap=0.0))
        ids = torch.randint(3, 120, (2, 10))
        all_ign = torch.full_like(ids, -100)

        def _forbid_item(self):
            raise AssertionError("Unexpected Tensor.item() sync inside CE loss")

        monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
        out = model(input_ids=ids, labels=all_ign, return_logits=(not use_chunked))
        out.loss.backward()
        monkeypatch.undo()

        assert torch.isfinite(out.ce_loss) and out.ce_loss.item() == 0.0
        assert all(torch.isfinite(p.grad).all() and (p.grad == 0).all() for p in model.parameters() if p.grad is not None)


def test_grow_model_preserves_bf16_dtype_copies_metadata_and_runs_direct_cli(tmp_path: Path):
    """grow_orrery must preserve BF16 dtype, copy tokenizer_build/generation_config, refuse in-place, and run directly."""
    import subprocess

    torch.manual_seed(24)
    src = OrreryForCausalLM(tiny_cfg(use_loop_cond=False)).bfloat16().eval()
    src_dir = tmp_path / "src_bf16"
    src.save_pretrained(src_dir, safe_serialization=True)
    (src_dir / "tokenizer_build.json").write_text('{"sample_layout": "row_groups"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="different from src_dir"):
        grow_orrery(src_dir, src_dir, num_experts=3)

    dst_dir = tmp_path / "dst_bf16"
    grow_orrery(src_dir, dst_dir, num_experts=3, num_experts_per_tok=2)
    dst = OrreryForCausalLM.from_pretrained(dst_dir)
    assert dst.model.embed_tokens.weight.dtype == torch.bfloat16
    assert dst.model.trunk[0].ffn.shared_expert.gate_proj.weight.dtype == torch.bfloat16
    assert (dst_dir / "tokenizer_build.json").is_file()
    assert (dst_dir / "generation_config.json").is_file()

    # Direct script invocation (not just python -m) must succeed without ImportError
    proc = subprocess.run(
        [sys.executable, str(ROOT / "orrery" / "grow_model.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_merge_experts_tied_and_untied_lm_head_and_incomplete_expert_guards(tmp_path: Path):
    """merge_experts must handle tied lm_head symmetrically, enforce untied lm_head, and refuse partial expert branches."""
    import json
    from safetensors.torch import save_file

    # 1. Tied base (safetensors omits lm_head) + .bin branch carrying tied lm_head -> must succeed
    base_tied = _save(tiny_cfg(num_experts=2, num_experts_per_tok=1, tie_word_embeddings=True), tmp_path / "base_t")
    (tmp_path / "base_t" / "tokenizer_build.json").write_text('{"v": 1}\n', encoding="utf-8")
    br_ok = tmp_path / "br_bin_ok"
    br_ok.mkdir()
    sd_ok = {k: v.clone() for k, v in base_tied.state_dict().items()}
    sd_ok["model.trunk.0.ffn.experts.0.down_proj.weight"].add_(0.25)
    assert "lm_head.weight" in sd_ok
    torch.save(sd_ok, br_ok / "pytorch_model.bin")
    res = merge_experts(tmp_path / "base_t", [(0, br_ok)], tmp_path / "merged_t", dtype="bf16")
    assert res["merged_experts"] == 1
    assert (tmp_path / "merged_t" / "tokenizer_build.json").is_file()
    assert json.loads((tmp_path / "merged_t" / "config.json").read_text(encoding="utf-8"))["dtype"] == "bfloat16"

    # 2. Tied base + branch with MUTATED lm_head.weight -> must refuse
    br_bad_lm = tmp_path / "br_bin_bad_lm"
    br_bad_lm.mkdir()
    sd_bad = {k: v.clone() for k, v in sd_ok.items()}
    sd_bad["lm_head.weight"] = sd_bad["lm_head.weight"] + 0.5
    torch.save(sd_bad, br_bad_lm / "pytorch_model.bin")
    with pytest.raises(ValueError, match="lm_head.weight"):
        merge_experts(tmp_path / "base_t", [(0, br_bad_lm)], tmp_path / "merged_bad_lm")

    # 3. Untied base (tie_word_embeddings=False) + branch MISSING lm_head.weight -> must refuse
    base_unt = _save(tiny_cfg(num_experts=2, num_experts_per_tok=1, tie_word_embeddings=False), tmp_path / "base_u")
    br_nolm = tmp_path / "br_nolm"
    br_nolm.mkdir()
    sd_nolm = {k: v.clone() for k, v in base_unt.state_dict().items() if k != "lm_head.weight"}
    sd_nolm["model.trunk.0.ffn.experts.0.down_proj.weight"].add_(0.25)
    save_file(sd_nolm, str(br_nolm / "model.safetensors"))
    with pytest.raises(ValueError, match="lm_head.weight"):
        merge_experts(tmp_path / "base_u", [(0, br_nolm)], tmp_path / "merged_nolm")

    # 4. Branch missing some layers' .experts.0.* tensors -> must refuse
    br_part = tmp_path / "br_partial"
    br_part.mkdir()
    sd_part = {
        k: v.clone()
        for k, v in base_unt.state_dict().items()
        if not k.startswith("model.trunk.1.ffn.experts.0.")
    }
    sd_part["model.trunk.0.ffn.experts.0.down_proj.weight"].add_(0.25)
    save_file(sd_part, str(br_part / "model.safetensors"))
    with pytest.raises(ValueError, match="missing .* expected expert tensor"):
        merge_experts(tmp_path / "base_u", [(0, br_part)], tmp_path / "merged_part")

    # 5. In-place output_dir == base_dir -> must refuse
    with pytest.raises(ValueError, match="different from base_dir"):
        merge_experts(tmp_path / "base_t", [(0, br_ok)], tmp_path / "base_t")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Inductor compile & FLA 1b-long checks")
def test_deltanet_native_solve_triangular_compiles_and_fla_1b_long_masked_bf16(monkeypatch):
    """Native solve_triangular compiles cleanly under Inductor BF16 autocast; FLA matches at 1b-long dims with mask."""
    # 1. Native solve_triangular under torch.compile on CUDA (FLA disabled)
    cfg = tiny_cfg(
        hidden_size=64, deltanet_heads=2, deltanet_head_dim=32, deltanet_chunk_size=64, trunk_layer_types=["deltanet"],
        num_trunk_layers=1, max_position_embeddings=256,
    )
    layer = GatedDeltaNetAttention(cfg).cuda()
    monkeypatch.setattr(modeling, "_FLA_CHUNK_GDN", None)
    monkeypatch.setattr(modeling, "_FLA_RECURRENT_GDN", None)
    comp = torch.compile(layer, backend="inductor")
    x = torch.randn(2, 64, 64, device="cuda", requires_grad=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = comp(x)
    y.pow(2).mean().backward()
    assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()
    monkeypatch.undo()

    # 2. FLA Triton at 1b-long dims (head_dim=64, chunk_size=64) with left-padding mask under BF16 autocast
    if modeling._FLA_CHUNK_GDN is None:
        pytest.skip("flash-linear-attention not installed")
    for decay_mode in ("mamba2", "logsigmoid"):
        cfg_l = tiny_cfg(
            hidden_size=128, deltanet_heads=2, deltanet_head_dim=64, deltanet_chunk_size=64,
            deltanet_decay_mode=decay_mode, trunk_layer_types=["deltanet"], num_trunk_layers=1,
            max_position_embeddings=256,
        )
        gdn = GatedDeltaNetAttention(cfg_l).cuda()
        x_l = torch.randn(2, 130, 128, device="cuda", requires_grad=True)
        mask = torch.ones(2, 130, device="cuda", dtype=torch.long)
        mask[1, :17] = 0
        c_fla, c_rec = modeling.OrreryCache(), modeling.OrreryCache()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y_fla = gdn(x_l, cache=c_fla, slot_idx=0, use_cache=True, force_recurrent=False, attention_mask=mask)
            y_rec = gdn(x_l.detach(), cache=c_rec, slot_idx=0, use_cache=True, force_recurrent=True, attention_mask=mask)
        assert (y_fla.float() - y_rec.float()).abs().max().item() < 3e-2
        assert (c_fla.delta_state[0].float() - c_rec.delta_state[0].float()).abs().max().item() < 2e-2
        y_fla.pow(2).mean().backward()
        assert torch.isfinite(x_l.grad).all()
